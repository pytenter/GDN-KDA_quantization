"""Run native FP32 GDN with ordinary, Snapshot, or circular Replay verification."""

from argparse import ArgumentParser
from array import array
from collections import Counter, defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
from threading import Event, Thread
import time

CONFIGURATIONS = ("A", "B-Snapshot", "B-Replay", "C-Replay")


def write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def install():
    import torch
    from sglang.srt.managers.scheduler import Scheduler

    config = os.environ["MOTIVATION_CONFIG"]
    if config != "A":
        from sglang.srt.speculative.eagle_worker_v2 import EagleDraftWorker

        original_init = EagleDraftWorker.__init__

        def share_before_profiling(self, *args, **kwargs):
            original_init(self, *args, **kwargs)
            target = self.target_worker.model_runner.model
            draft = self.draft_runner.model
            assert type(draft).__name__ == "Qwen3_5ForCausalLMMTP"
            embedding, head = target.get_embed_and_head()
            draft.set_embed_and_head(embedding, head)
            actual_embedding, actual_head = draft.get_embed_and_head()
            assert actual_embedding.data_ptr() == embedding.data_ptr()
            assert actual_head.data_ptr() == head.data_ptr()
            assert embedding.shape[1]==2560 and embedding.data_ptr()==head.data_ptr()
            assert embedding.dtype==torch.bfloat16
            from weight4 import check_mtp
            check_mtp(draft)
            torch.cuda.empty_cache()
            self.motivation_shared_weights = str(actual_embedding.dtype), str(actual_head.dtype)

        EagleDraftWorker.__init__ = share_before_profiling
    if config == "C-Replay":
        from draft_window import install as install_window

        install_window()
    if os.environ.get("MOTIVATION_TRACE"):
        if os.environ.get("MOTIVATION_BATCH_TRACE") == "1":
            from batch_trace import install as install_trace
        else:
            from replay_trace import install as install_trace

        install_trace()

    original_run = Scheduler.run_batch
    original_state = Scheduler.get_internal_state
    histogram = Counter()
    stage_events = defaultdict(list)
    verifies = []

    def run_batch(self, batch, *args, **kwargs):
        mode = batch.forward_mode
        size = len(batch.reqs)
        result = original_run(self, batch, *args, **kwargs)
        graph = int(bool(getattr(result, "can_run_cuda_graph", False)))
        histogram[f"{mode.name}/{size}/{graph}"] += 1
        return result

    def internal_state(self, *args, **kwargs):
        result = original_state(self, *args, **kwargs)
        runner = self.tp_worker.model_runner
        pool = runner.req_to_token_pool.mamba_pool
        cache = pool.mamba_cache
        buffers = {}
        for name in ("temporal", "intermediate_ssm", "replayssm_d", "replayssm_k",
                     "replayssm_g", "replayssm_rawv", "replayssm_rawk", "replayssm_beta"):
            item = getattr(cache, name, None)
            if item is not None:
                buffers[name] = {"shape": list(item.shape), "dtype": str(item.dtype),
                                 "bytes": item.numel() * item.element_size()}
        elapsed_stages = None
        rounds = None
        if stage_events:
            torch.cuda.synchronize()
            elapsed_stages = {name: [start.elapsed_time(end) for start, end in events]
                              for name, events in stage_events.items()}
            rounds = [lens.cpu().tolist() for lens in verifies]
            verifies.clear()
            stage_events.clear()
        result.internal_state["motivation"] = {
            "batch_histogram": dict(histogram),
            "buffers": buffers,
            "snapshot": "intermediate_ssm" in buffers,
            "periodic_replay": pool.replayssm_cache_base is not None and not pool.replayssm_spec_fold,
            "ring_length": pool.linear_replayssm_cache_len,
            "state_kv_dtype": str(runner.token_to_kv_pool.dtype),
            "allocator": [torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()],
            "diagnostic_stages_ms": elapsed_stages,
            "diagnostic_verify_commits": rounds,
            "shared_mtp_weights": (None if self.draft_worker is None
                                   else self.draft_worker.draft_worker.motivation_shared_weights),
        }
        return result

    Scheduler.run_batch = run_batch
    Scheduler.get_internal_state = internal_state

    if os.environ.get("MOTIVATION_DIAGNOSTIC") == "1":
        from sglang.srt.speculative.eagle_worker_v2 import EAGLEWorkerV2, EagleDraftWorker

        def instrument(cls, method):
            original = getattr(cls, method)

            def timed(self, *args, **kwargs):
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                output = original(self, *args, **kwargs)
                end.record()
                stage_events[method].append((start, end))
                if method == "verify":
                    verifies.append(output.accept_lens.detach().clone())
                return output

            setattr(cls, method, timed)

        instrument(EAGLEWorkerV2, "verify")
        instrument(EagleDraftWorker, "draft")
        instrument(EagleDraftWorker, "_draft_extend_for_decode")


def peak_monitor():
    ready = Event()
    samples = []

    def read_gpu():
        cmd = ["nvidia-smi", "-i", os.environ["CUDA_VISIBLE_DEVICES"],
               "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
        while not ready.is_set():
            try:
                used = int(subprocess.check_output(cmd, text=True, timeout=4).strip())
                samples.append((time.monotonic(),used))
            except (OSError, ValueError, subprocess.SubprocessError):
                pass
            ready.wait(0.25)

    thread = Thread(target=read_gpu, daemon=True)
    thread.start()
    return ready, thread, samples


def flags(args, model, context, kv_tokens, prefill):
    decode = (dict(backend="disabled") if args.eager
              else dict(backend="full", bs=sorted({1, args.batch}), max_bs=args.batch))
    graph = json.dumps(dict(decode=decode, prefill=dict(backend="disabled")))
    result = [
        "--model-path", str(model), "--language-only", "--tp-size", "1", "--dtype", "bfloat16",
        "--device", "cuda", "--context-length", str(context), "--max-total-tokens", str(kv_tokens),
        "--mem-fraction-static", str(args.mem_fraction), "--sampling-backend", "pytorch",
        "--attention-backend", "triton", "--linear-attn-backend", "triton",
        "--linear-attn-verify-backend", "triton", "--cuda-graph-config", graph,
        "--disable-radix-cache", "--mamba-radix-cache-strategy", "no_buffer",
        "--mamba-ssm-dtype", "float32", "--max-running-requests", str(args.batch),
        "--host", "127.0.0.1", "--port", str(args.port),
        "--chunked-prefill-size", str(prefill), "--max-prefill-tokens", str(prefill),
        "--random-seed", "1", "--stream-interval", "1", "--decode-log-interval", "1000000",
    ]
    if args.phase in ("gsm", "speed", "diagnostic"):
        result += ["--log-level", "warning"]
    if args.config != "A":
        result += [
            "--speculative-algorithm", "NEXTN", "--speculative-draft-model-path", str(model),
            "--speculative-num-steps", "3", "--speculative-eagle-topk", "1",
            "--speculative-num-draft-tokens", "4",
            "--speculative-accept-threshold-single", "1.0",
            "--speculative-accept-threshold-acc", "1.0",
        ]
    if args.config.endswith("Replay"):
        result += ["--enable-linear-replayssm-spec", "--linear-replayssm-cache-len", "16"]
    return result


def generate(engine, cases, cap, ignore_eos):
    params = dict(temperature=0, top_k=1, top_p=1.0, sampling_seed=1, max_new_tokens=cap,
                  ignore_eos=ignore_eos, no_stop_trim=True)
    start = time.perf_counter()
    first = {}
    streams = {}
    early = {}
    last = {}
    cut = None
    for item in engine.generate(input_ids=[c["input_ids"] for c in cases], sampling_params=params, stream=True):
        now = time.perf_counter() - start
        index = item.get("index", 0)
        meta = item["meta_info"]
        n = meta["completion_tokens"]
        if n and index not in first:
            first[index] = (now, n)
        if n:
            streams[index] = n
        if cut is None and len(first) == len(cases):
            cut = now
            early = dict(streams)
        last[index] = item
    elapsed = time.perf_counter() - start
    assert len(last) == len(first) == len(cases) and cut is not None
    rows = []
    for index, case in enumerate(cases):
        item = last[index]
        meta = item["meta_info"]
        output = item["output_ids"]
        finish = meta["finish_reason"]
        assert meta["prompt_tokens"] == case["prompt_tokens"]
        assert 0 < len(output) == meta["completion_tokens"] <= cap
        assert finish["type"] in ("stop","length"), finish
        assert finish["type"] != "length" or len(output) == cap
        assert not (ignore_eos and len(output) != cap)
        assert meta.get("cached_tokens", 0) == meta.get("num_retractions", 0) == 0
        verify = int(meta.get("spec_verify_ct") or 0)
        accepted = int(meta.get("spec_accepted_drafts") or 0)
        proposed = int(meta.get("spec_proposed_drafts") or 0)
        if verify:
            assert proposed == verify * 3 and 0 <= accepted <= proposed
        rows.append(dict(id=case["id"], input_sha256=case["input_sha256_uint32le"],
                         prompt_tokens=case["prompt_tokens"], output=output,
                         output_sha256=sha256(array("I", output).tobytes()).hexdigest(),
                         output_tokens=len(output), finish=finish,
                         ttft_seconds=first[index][0], first_tokens=first[index][1],
                         tokens_at_batch_decode_start=early[index], verify_rounds=verify,
                         accepted_drafts=accepted, proposed_drafts=proposed))
    decode_tokens = sum(r["output_tokens"] - r["tokens_at_batch_decode_start"] for r in rows)
    return dict(requests=rows, actual_batch=len(rows), wall_seconds=elapsed,
                decode_seconds=elapsed-cut, decode_tokens=decode_tokens, prefill_end_seconds=cut)


def main():
    parser = ArgumentParser()
    parser.add_argument("config", choices=CONFIGURATIONS)
    parser.add_argument("phase", choices=("smoke", "capacity", "gsm", "speed", "diagnostic", "trace"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--input", choices=("gsm8k", "speed8", "speed32"), default="gsm8k")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--cap", type=int)
    parser.add_argument("--port", type=int, default=33772)
    parser.add_argument("--mem-fraction", type=float, default=0.94)
    parser.add_argument("--eager", action="store_true")
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    os.environ["MOTIVATION_CONFIG"] = args.config
    if args.phase == "diagnostic":
        os.environ["MOTIVATION_DIAGNOSTIC"] = "1"
    if args.phase == "trace":
        os.environ["MOTIVATION_TRACE"] = str(args.output)
        if args.batch > 1:
            os.environ["MOTIVATION_BATCH_TRACE"] = "1"
        if args.reference is not None:
            os.environ["MOTIVATION_REFERENCE"] = str(args.reference)
    if args.config == "C-Replay" and args.phase == "smoke":
        os.environ["MOTIVATION_WINDOW_AUDIT"] = str(args.output/"window_reads.jsonl")

    import sglang
    import torch
    import triton
    from sglang.srt.server_args import ServerArgs

    root = Path(os.environ["MOTIVATION_ROOT"])
    model = root / "models/Qwen3.5-9B"
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (8, 9)
    props = torch.cuda.get_device_properties(0)
    assert "GPU-" + str(props.uuid).removeprefix("GPU-") == os.environ["CUDA_VISIBLE_DEVICES"]
    inputs = json.loads((root / "inputs" / (args.input + ".json")).read_bytes())
    cases = inputs["cases"][args.offset:]
    cases = cases[:args.limit]
    is_gsm = args.input == "gsm8k"
    cap = args.cap or (256 if is_gsm else 4096)
    if args.phase == "capacity":
        groups = [cases[i:i+args.batch] for i in range(0, len(cases), args.batch)]
        cases = max((g for g in groups if len(g)==args.batch), key=lambda g: sum(r["prompt_tokens"] for r in g))
    ignore_eos = is_gsm
    prefill = max(4096, max(r["prompt_tokens"] for r in inputs["cases"])*args.batch) if is_gsm else 4096
    context = max(r["prompt_tokens"] for r in [*inputs["cases"], *inputs["warm"]]) + cap + 64
    kv_tokens = (context + 32) * args.batch
    argv = flags(args, model, context, kv_tokens, prefill)
    write(args.output/"manifest.json", {
        "phase": args.phase, "config": args.config, "batch": args.batch,
        "model_files": json.loads((root/"ops/weight-shards.json").read_bytes()),
        "gpu": props.name, "gpu_uuid": os.environ["CUDA_VISIBLE_DEVICES"], "cc": [props.major, props.minor],
        "torch": torch.__version__, "triton": triton.__version__, "cuda": torch.version.cuda,
        "sglang": sglang.__version__, "sglang_source": str(Path(sglang.__file__).resolve()),
        "argv": argv, "dataset": inputs["dataset"], "revision": inputs["revision"], "split": inputs["split"],
        "inputs": [{k:v for k,v in case.items() if k != "input_ids"} for case in cases],
        "ignore_eos": ignore_eos, "max_new_tokens": cap, "prefill_chunk": prefill,
    })
    ap = ArgumentParser()
    ServerArgs.add_cli_args(ap)
    parsed = ServerArgs.from_cli_args(ap.parse_args(argv))
    install()
    done, thread, peaks = peak_monitor()
    try:
        engine = sglang.Engine(server_args=parsed)
        try:
            before = engine.get_server_info()
            available_kv_tokens = before["max_total_num_tokens"]
            assert available_kv_tokens >= max(r["prompt_tokens"] for r in cases)+cap+4, available_kv_tokens
            physical = before["internal_states"][0]["motivation"]
            physical["requested_kv_tokens"] = kv_tokens
            physical["resolved_kv_tokens"] = available_kv_tokens
            assert physical["buffers"]["temporal"]["dtype"] == "torch.float32"
            assert physical["snapshot"] == (args.config == "B-Snapshot")
            assert physical["periodic_replay"] == args.config.endswith("Replay")
            assert physical["ring_length"] == 16
            write(args.output/"physical.json", physical)
            warm = inputs["warm"]
            generate(engine, [warm[i % len(warm)] for i in range(args.batch)], 32, ignore_eos)
            baseline = engine.get_server_info()["internal_states"][0]["motivation"]
            if args.phase == "trace":
                (args.output/"trace.on").touch()
            formal_start = time.monotonic()
            for begin in range(0, len(cases), args.batch):
                group = cases[begin:begin+args.batch]
                receipt = generate(engine, group, cap, ignore_eos)
                if args.config == "A":
                    assert all(r["verify_rounds"] == 0 for r in receipt["requests"])
                else:
                    assert all(r["verify_rounds"] > 0 or (not ignore_eos and r["output_tokens"] == 1)
                               for r in receipt["requests"])
                if args.phase == "diagnostic":
                    details = engine.get_server_info()["internal_states"][0]["motivation"]
                    receipt["stage_diagnostic"] = {
                        "events": details["diagnostic_stages_ms"],
                        "verify_commits": details["diagnostic_verify_commits"],
                    }
                receipt["group"] = begin // args.batch
                with (args.output/"batches.jsonl").open("a") as stream:
                    stream.write(json.dumps(receipt, separators=(",", ":"), allow_nan=False) + "\n")
                print("TIMED", args.config, args.input, args.batch, receipt["group"],
                      len(group), receipt["wall_seconds"], flush=True)
            formal_end = time.monotonic()
            tail = engine.get_server_info()["internal_states"][0]["motivation"]
            counts = Counter(tail["batch_histogram"])
            counts.subtract(baseline["batch_histogram"])
            tail["measured_batch_histogram"] = {k:v for k,v in counts.items() if v}
            if args.phase == "capacity":
                full_steps = counts[f"DECODE/{args.batch}/1"]
                assert full_steps >= 32, tail["measured_batch_histogram"]
            write(args.output/"complete.json", dict(cases=len(cases), physical=tail,
                  peak_used_mib=max((used for _,used in peaks), default=None),
                  peak_timed_mib=max((used for at,used in peaks if formal_start<=at<=formal_end), default=None)))
        finally:
            engine.shutdown()
    finally:
        done.set()
        thread.join()


if __name__ == "__mp_main__":
    install()
elif __name__ == "__main__":
    main()
