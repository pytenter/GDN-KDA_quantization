"""Fixed-round, full-batch vLLM timing for the PRO 6000 4K/8K experiment."""

import argparse
from array import array
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import time


AUTHOR = "cd137e74928ce7284aef087233a390360d3ff073"
DEFAULT_BASE = os.environ.get("PRO6000_ASSETS", "/srv/pro6000-assets")
STEPS, WARM, MAX_NEW = 64, 8, 768


def kda_cache_bytes(context, batch):
    # 40 GiB allocated 5,201 blocks. 8K batch 256 needs at least 5,377.
    return (42 if (context, batch) == (8192, 256) else 40) * 2**30


def save(path, value):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def load_inputs(base, model, length, batch):
    if model == "gdn":
        book_dir, ledger, tokens = base / "assets", "prompts.json", "tokens"
    else:
        book_dir = base / "experiments/pro6000_gdn_kda_decode_20261206/inputs"
        ledger, tokens = "ling_prompts.json", "ling_tokens"
    book_path = book_dir / ledger
    book = json.loads(book_path.read_bytes())
    cases = book["ordered"][:batch]
    assert len(set(cases)) == batch
    ids, manifest = {}, {}
    for case in cases:
        full = book["inputs"][case]["inputs"]
        label = str(length)
        if label in full:
            raw = (book_dir / tokens / f"{case}.{label}.u32").read_bytes()
            assert sha256(raw).hexdigest() == full[label]["sha256"]
        else:
            # Derive the suffix boundary from the same Ling tokenizer used
            # by the frozen 4K producer and verify the original 4K bytes.
            from transformers import AutoTokenizer

            tokenizer = getattr(load_inputs, "ling_tokenizer", None)
            if tokenizer is None:
                tokenizer = AutoTokenizer.from_pretrained(ling_assets(base) / "Ling-3.0-tiny",
                                                          local_files_only=True, trust_remote_code=True)
                load_inputs.ling_tokenizer = tokenizer
            original = (book_dir / tokens / f"{case}.32K.u32").read_bytes()
            assert sha256(original).hexdigest() == full["32K"]["sha256"]
            source = array("I")
            source.frombytes(original)
            close = len(source) - 1 - source[::-1].index(tokenizer.eos_token_id)
            suffix = source[close:]
            assert 0 < len(suffix) < 64 and len(source) >= length
            old = source[:4096-len(suffix)] + suffix
            assert sha256(old.tobytes()).hexdigest() == full["4096"]["sha256"]
            raw = (source[:length-len(suffix)] + suffix).tobytes()
        ids[case] = array("I")
        ids[case].frombytes(raw)
        assert len(ids[case]) == length
        manifest[case] = {"tokens": length, "sha256": sha256(raw).hexdigest()}
    return ids, manifest, sha256(book_path.read_bytes()).hexdigest()


def ling_assets(base):
    return base / "experiments/pro6000_kda_32k_tilelang_20261206/assets"


def model_files(model):
    return {p.name: sha256(p.read_bytes()).hexdigest() for p in sorted(model.glob("*.json"))
            if p.name in ("config.json", "model.safetensors.index.json", "tokenizer_config.json")}


def adaptation_hashes():
    return {p.name:sha256(p.read_bytes()).hexdigest() for p in sorted(Path(__file__).parent.glob("*.py"))}


def install_lq(model, batch, strategy, diagnostic):
    from leapquant import kernels as lk

    timers = Counter()
    # Only resource tuning on SM120, preserve the pinned author's math.
    tuning = {"make_gdn_step": dict(NSTAGE=2, NCG=1, NNW=2), "make_flush": dict(NCG=1)}
    for name, settings in tuning.items():
        original = getattr(lk, name)

        def factory(*pos, _fn=original, _settings=settings, _name=name, **kw):
            kernel = _fn(*pos, **dict(kw, **_settings))
            if not diagnostic:
                return kernel

            def traced(*args, **kwargs):
                timers[_name] += 1
                return kernel(*args, **kwargs)

            return traced

        setattr(lk, name, factory)
    if model == "gdn":
        import gdn_verify

        os.environ["VLLM_GDN_DECODE_KERNEL"] = "triton"
        gdn_verify.install(batch, trace=diagnostic)
    else:
        from ling_kda import install_ling
        from gdn_verify import enable_trace

        install_ling(batch * (4 if strategy != "A" else 1))
        if diagnostic:
            enable_trace()
    return timers


def run(args):
    revision = adaptation_hashes()
    args.out.mkdir(parents=True, exist_ok=False)
    os.environ.update(VLLM_ENABLE_V1_MULTIPROCESSING="0", VLLM_USE_V2_MODEL_RUNNER="0", VLLM_PLUGINS="",
                      VLLM_WORKER_MULTIPROC_METHOD="spawn", HF_HUB_OFFLINE="1",
                      FLASHINFER_CUDA_ARCH_LIST="12.0a", VLLM_USE_FLASHINFER_SAMPLER="0",
                      VLLM_GDN_DECODE_KERNEL="triton")
    import torch
    import leapquant
    import tilelang
    import vllm
    from vllm import EngineArgs, SamplingParams
    from vllm.sampling_params import RequestOutputKind
    from vllm.v1.engine.llm_engine import LLMEngine

    assert vllm.__version__ == "0.30.0" and tilelang.__version__ == "0.1.12"
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (12, 0)
    card = torch.cuda.get_device_properties(0)
    assert str(card.uuid).lower().removeprefix("gpu-") == "77ced253-a332-7481-b0a0-75d3237bf389"
    spec = args.strategy != "A"
    width = 4 if spec else 1
    tokens, inputs, book_sha = load_inputs(args.base, args.model, args.length, args.batch)
    draft = None
    if args.model == "gdn":
        model = args.base / "assets/Qwen3.5-9B"
    else:
        model = ling_assets(args.base) / "Ling-3.0-tiny"
        draft = ling_assets(args.base) / "Ling-MTP-verified"
    if args.strategy == "F":
        # F must never be timed with a full-history fallback.
        from rift_vllm import install_target_guided

        rift_receipt = install_target_guided(args.model, 2048)
    else:
        rift_receipt = None
    if args.strategy == "B" and args.diagnostic:
        from vllm_draft_receipt import install_full_history_probe

        full_history_receipt = install_full_history_probe()
    else:
        full_history_receipt = None
    calls = install_lq(args.model, args.batch, args.strategy, args.diagnostic) if args.precision == "lq" else Counter()
    cfg = dict(model=str(model), tensor_parallel_size=1, dtype="bfloat16",
               kv_cache_dtype="auto", mamba_ssm_cache_dtype="float32", trust_remote_code=args.model == "kda",
               gpu_memory_utilization=0.88, max_num_seqs=args.batch,
               max_model_len=args.length+1024, max_num_batched_tokens=8192,
               enable_prefix_caching=False, enable_chunked_prefill=True, language_model_only=True,
               async_scheduling=False, disable_log_stats=True, enable_flashinfer_autotune=False,
               compilation_config=dict(cudagraph_mode="FULL_DECODE_ONLY",
                                       cudagraph_capture_sizes=[args.batch*width]))
    if args.diagnostic:
        cfg.update(enforce_eager=True, compilation_config=dict(cudagraph_mode="NONE"))
    if args.model == "kda":
        # Keep Ling's BF16 expert matmul backend fixed across both precision
        # arms and both draft policies.
        cfg["moe_backend"] = "triton"
        # The author creates per-slot W16 buffers on first use, after vLLM
        # sizes its backing pools. Reserve that headroom equally for all Ling
        # arms, including the FP32 controls.
        cfg["kv_cache_memory_bytes"] = kda_cache_bytes(args.length, args.batch)
    if spec:
        cfg["speculative_config"] = dict(method="mtp", num_speculative_tokens=3)
        if draft is not None:
            cfg["speculative_config"]["model"] = str(draft)
    save(args.out/"manifest.json", dict(model=args.model, precision=args.precision, strategy=args.strategy,
         context=args.length, batch=args.batch, repeat=args.repeat, diagnostic=args.diagnostic,
         gpu=card.name, uuid=str(card.uuid), vllm=vllm.__version__, tilelang=tilelang.__version__,
         torch=torch.__version__, cuda=torch.version.cuda, author_commit=AUTHOR, config=cfg,
         author_source_sha256={name:sha256((Path(leapquant.__file__).parent/name).read_bytes()).hexdigest()
                               for name in ("kernels.py", "state.py", "vllm/gdn.py", "vllm/glm.py")},
         width=width, steps=STEPS, warm_min=WARM, max_new_tokens=MAX_NEW, inputs=inputs,
         model_files=model_files(model), draft_files=model_files(draft or model) if spec else None,
         model_runner="vLLM V1 GPUModelRunner",
         prefill_policy="suppress draft IDs until all requests have emitted one token",
         frozen_book_sha256=book_sha, adaptation_sha256=revision))
    engine = LLMEngine.from_engine_args(EngineArgs(**cfg))
    scheduler = engine.engine_core.engine_core.scheduler
    cache = scheduler.kv_cache_config
    save(args.out/"capacity.json", dict(blocks=cache.num_blocks, groups=[
        dict(layers=g.layer_names, type=type(g.kv_cache_spec).__name__,
             block_size=g.kv_cache_spec.block_size, page_bytes=g.kv_cache_spec.page_size_bytes,
             speculative_blocks=getattr(g.kv_cache_spec, "num_speculative_blocks", 0))
        for g in cache.kv_cache_groups]))
    schedule, replay = scheduler.schedule, torch.cuda.CUDAGraph.replay
    tracking, replays, preemptions = False, 0, 0
    active = Counter()

    def schedule_tracked(*pos, **kw):
        nonlocal preemptions
        scheduled = schedule(*pos, **kw)
        if tracking:
            rows = scheduled.num_scheduled_tokens
            active[len(rows), sum(rows.values())] += 1
            preemptions += len(getattr(scheduled, "preempted_req_ids", None) or ())
        return scheduled

    def replay_tracked(graph, *pos, **kw):
        nonlocal replays
        if tracking:
            replays += 1
        return replay(graph, *pos, **kw)

    scheduler.schedule = schedule_tracked
    torch.cuda.CUDAGraph.replay = replay_tracked
    pending = {case: [] for case in tokens}
    probabilities = {case: [] for case in tokens}

    def step():
        emitted = 0
        for response in engine.step():
            ids = response.outputs[0].token_ids
            pending[response.request_id].extend(ids)
            if args.diagnostic and ids:
                distributions = response.outputs[0].logprobs
                assert distributions is not None and len(distributions) == len(ids)
                probabilities[response.request_id].extend(
                    {str(i): value.logprob for i, value in distribution.items()}
                    for distribution in distributions)
            emitted += len(ids)
        return emitted

    try:
        for case, ids in tokens.items():
            engine.add_request(case, {"prompt_token_ids": ids.tolist()}, SamplingParams(
                temperature=0, top_k=1, top_p=1, seed=1, max_tokens=MAX_NEW,
                logprobs=5 if args.diagnostic else None,
                ignore_eos=True, detokenize=False, output_kind=RequestOutputKind.DELTA))
        update_draft_ids = scheduler.update_draft_token_ids if spec else None
        if spec:
            scheduler.update_draft_token_ids = lambda *p, **kw: None
        try:
            for _ in range(args.length * args.batch // 4096 + MAX_NEW):
                if min(map(len, pending.values())) >= 1:
                    break
                assert engine.has_unfinished_requests(), "Requests ended during fan-in"
                step()
            assert min(map(len, pending.values())) >= 1
        finally:
            if spec:
                scheduler.update_draft_token_ids = update_draft_ids
        for _ in range(MAX_NEW):
            if min(map(len, pending.values())) >= WARM:
                break
            assert engine.has_unfinished_requests(), "Requests ended during prefill/warmup"
            step()
        starts = {case: len(v) for case, v in pending.items()}
        assert min(starts.values()) >= WARM and max(starts.values()) + width*STEPS < MAX_NEW, starts
        before = rift_receipt() if rift_receipt else None
        draft_before = full_history_receipt() if full_history_receipt else None
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        print("CLOCK_START", flush=True)
        tracking = True
        start = time.perf_counter()
        per_round, graph_per_round = [], []
        for _ in range(STEPS):
            before_replay = replays
            per_round.append(step())
            graph_per_round.append(replays - before_replay)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        tracking = False
        assert active == {(args.batch, args.batch * width): STEPS}, active
        assert preemptions == 0 and (args.diagnostic or min(graph_per_round) >= 1), (preemptions, graph_per_round)
        committed = sum(per_round)
        outputs = {}
        for case, ids in pending.items():
            emitted = ids[starts[case]:]
            assert STEPS <= len(emitted) <= width*STEPS
            outputs[case] = dict(start=starts[case], count=len(emitted),
                                 sha256=sha256(array("I", emitted).tobytes()).hexdigest())
        assert committed == sum(p["count"] for p in outputs.values())
        assert all(args.batch <= n <= args.batch*width for n in per_round)
        if args.diagnostic:
            paths = []
            if args.precision == "lq":
                from gdn_verify import drain_trace

                paths = drain_trace()
            save(args.out/"kernel_calls.json", dict(factory_calls=dict(calls), path_events=paths))
            save(args.out/"greedy_trace.json", dict(token_ids=pending, top_logprobs=probabilities))
        after = rift_receipt() if rift_receipt else None
        if after is not None:
            assert after["budget"]==2048 and after["refreshes"]>before["refreshes"], (before, after)
            assert after["dense_decode_reads"]==before["dense_decode_reads"], (before, after)
            for index in range(3):
                assert after["decode_reads"][index]-before["decode_reads"][index]>=STEPS, (before, after)
                assert after["history_budget_reads"][index]-before["history_budget_reads"][index] >= args.batch*STEPS
        save(args.out/"timing.json", dict(seconds=elapsed, committed=committed,
             tok_s=committed/elapsed, graph_replays=replays, graph_replays_per_round=graph_per_round,
             per_round=per_round,
             active_rows=[[n, count, steps] for (n, count),steps in active.items()],
             preemptions=preemptions, outputs=outputs,
             peak_allocated_bytes=torch.cuda.max_memory_allocated(),
             peak_reserved_bytes=torch.cuda.max_memory_reserved(),
             draft_history_start=None if not spec else [args.length + min(starts.values()) - 1,
                                                       args.length + max(starts.values()) - 1],
             full_draft_metadata_before=draft_before,
             full_draft_metadata_after=full_history_receipt() if full_history_receipt else None,
             selection_before=before, selection_after=after))
        print(f"DONE {committed/elapsed:.3f} tok/s",flush=True)
    finally:
        torch.cuda.CUDAGraph.replay = replay


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--base", type=Path, default=Path(DEFAULT_BASE))
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--model", choices=("gdn", "kda"), required=True)
    cli.add_argument("--precision", choices=("fp", "lq"), required=True)
    cli.add_argument("--strategy", choices=("A", "B", "F"), required=True)
    cli.add_argument("--length", type=int, choices=(4096, 8192), required=True)
    cli.add_argument("--batch", type=int, choices=(1, 2, 32, 128, 256), required=True)
    cli.add_argument("--repeat", type=int, required=True)
    cli.add_argument("--diagnostic", action="store_true")
    run(cli.parse_args())


if __name__ == "__main__":
    main()
