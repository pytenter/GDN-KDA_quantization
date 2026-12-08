"""AIME26 engine runner for the historical LeapQuant AR and native-W16 NEXTN arms."""
from argparse import ArgumentParser
from pathlib import Path
import os
import sys
import time

from table1_common import (CAP, CONTEXT, ROOT, SEEDS, STOPS, STUDY, checked_device, digest, frozen_inputs, jobs_for,
                    read, save, tokens_hash, unit_path, utc, verify_unit)

NATIVE = Path(__file__).parent / "native"
FROZEN_LEAP = STUDY / "run/dual_4090_splitverify_replay_20261204.n5KCF3"


def install():
    """Apply the same hooks in the launcher and the spawned SGLang scheduler."""
    mode = os.environ["TABLE1_MODE"]
    evidence = Path(os.environ["STAGE0_SPEC_EVIDENCE"])
    native = mode != "LeapQuant"
    if native:
        sys.path.insert(0, str(NATIVE))
        import qwen_hooks
        if mode == "NativeF2048":
            from selector_f import install as inject_selection
            inject_selection(qwen_hooks)
        else:
            qwen_hooks.install()
    else:
        sys.path.insert(0, str(FROZEN_LEAP))
        import benchmark
        assert Path(benchmark.__file__).resolve().parent == FROZEN_LEAP
        assert benchmark.MODEL == "gdn" and benchmark.ARM == "leap" and benchmark.CAPACITY == CONTEXT
        benchmark.install()

    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
    import torch

    original_seeds = SamplingBatchInfo.from_schedule_batch.__func__
    observed = set()

    def seeds(cls, batch, vocab_size):
        result = original_seeds(cls, batch, vocab_size)
        supplied = tuple(req.sampling_params.sampling_seed for req in batch.reqs)
        if supplied and all(isinstance(seed, int) for seed in supplied):
            assert len(supplied) == 1 and result.sampling_seed is not None
            if supplied[0] not in observed:
                actual = tuple(result.sampling_seed.reshape(-1).cpu().tolist())
                assert actual == supplied
                save(evidence / f"seed-{supplied[0]}.json",
                     dict(seed=supplied[0], deterministic_inference=native, explicit_tensor=True))
                observed.add(supplied[0])
        return result

    SamplingBatchInfo.from_schedule_batch = classmethod(seeds)
    forward = ModelRunner.forward
    witnessed = False

    def graph(runner, batch, *args, **kwargs):
        nonlocal witnessed
        output = forward(runner, batch, *args, **kwargs)
        verification = batch.forward_mode.is_target_verify()
        expected = verification if native else batch.forward_mode.is_decode()
        if not witnessed and not runner.is_draft_worker and expected and (evidence / "warmed").is_file():
            if not output.can_run_graph:
                raise RuntimeError("Target forward did not execute a CUDA Graph replay")
            runner_graph = runner.decode_cuda_graph_runner
            assert runner_graph is not None and runner_graph.capture_bs == [1]
            save(evidence / "graph.json", dict(real_graph_replay=True, verify=verification, capture_bs=[1],
                 verify_positions=batch.input_ids.numel() if verification else None))
            witnessed = True
        return output

    ModelRunner.forward = graph
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def arguments(mode, slot, target):
    if mode == "LeapQuant":
        import benchmark
        flags = benchmark.flags()
    else:
        flags = list(read(STUDY / "run/gdn_cuda_graph/qualification/runtime.json")["args"])
        flags += ["--enable-deterministic-inference", "--chunked-prefill-size", "-1",
                  "--max-prefill-tokens", "4096", "--stream-interval", "64",
                  "--speculative-algorithm", "NEXTN", "--speculative-draft-model-path", str(target),
                  "--speculative-num-steps", "3", "--speculative-eagle-topk", "1",
                  "--speculative-num-draft-tokens", "4", "--speculative-accept-threshold-single", "1.0",
                  "--speculative-accept-threshold-acc", "1.0"]
    for opt, value in (("--port", 34300 + slot), ("--context-length", CONTEXT),
                       ("--max-total-tokens", CONTEXT), ("--model-path", target)):
        flags[flags.index(opt) + 1] = str(value)
    assert "--disable-radix-cache" in flags and flags[flags.index("--host") + 1] == "127.0.0.1"
    assert flags[flags.index("--tp-size") + 1] == flags[flags.index("--max-running-requests") + 1] == "1"
    return flags


def generate(engine, case, seed, sampler, mode, *, cap=CAP, ignore_eos=False, progress=None):
    """The existing streamed runner with the frozen sampling settings and finish checks."""
    opts = dict(max_new_tokens=cap, sampling_seed=seed, temperature=sampler["temperature"],
                top_k=sampler["top_k"], top_p=sampler["top_p"], presence_penalty=sampler["presence_penalty"],
                repetition_penalty=sampler.get("repetition_penalty", 1.0), stop_token_ids=list(STOPS),
                ignore_eos=ignore_eos, no_stop_trim=True)
    start = time.monotonic()
    first = last = None
    next_report = 1
    for item in engine.generate(input_ids=case["ids"], sampling_params=opts, stream=True):
        elapsed = time.monotonic() - start
        n = int(item["meta_info"]["completion_tokens"])
        if n and first is None:
            first = (elapsed, n)
        if progress is not None and n >= next_report:
            save(progress, dict(tokens=n, elapsed_seconds=elapsed, updated=utc()))
            next_report = (n // 512 + 1) * 512
        last = item
    elapsed = time.monotonic() - start
    assert first is not None and last is not None
    meta = last["meta_info"]
    ids = list(last["output_ids"])
    assert 0 < len(ids) <= cap and len(ids) == int(meta["completion_tokens"])
    assert int(meta["prompt_tokens"]) == len(case["ids"]) and int(meta["num_retractions"]) == 0
    assert not meta.get("cached_tokens") and (int(meta.get("spec_verify_ct") or 0) > 0) == (mode != "LeapQuant")
    finish = meta["finish_reason"]
    if ignore_eos:
        assert len(ids) == cap and finish["type"] == "length"
    else:
        assert all(token not in STOPS for token in ids[:-1])
        if ids[-1] in STOPS:
            assert finish["type"] == "stop" and finish.get("matched") in STOPS
        else:
            assert finish["type"] == "length" and len(ids) == cap
    return ids, dict(end="eos" if finish["type"] == "stop" else "length", elapsed_seconds=elapsed,
                     first_seconds=first[0], first_tokens=first[1], engine_meta=meta, sampling_params=opts)


def check_physical(mode, evidence, gpu):
    physical = read(evidence / "physical.json")
    bound = read(evidence / "bound.json")
    graph = read(evidence / "graph.json")
    assert graph["real_graph_replay"] and graph["capture_bs"] == [1]
    # The frozen LeapQuant writer records device binding in bound.json.
    # gpu was checked against the selected physical card before engine startup.
    assert bound["gpu"] == gpu and bound["layers"] == 24 and bound["native_dense_bytes"] == 0
    if mode != "LeapQuant" or "gpu" in physical:
        assert physical["gpu"] == gpu
    assert physical["window"] == 16 and len(physical["layers"]) == 24
    if mode == "LeapQuant":
        assert not graph["verify"] and not bound["speculative"]
        assert physical["graph"] and physical["basis"] == "native" and physical["leapquant_rank"] == 4
        assert not physical["dense_state"] and physical["exact_sm89"] and physical["speculative_stage_slots"] == 0
    else:
        assert graph["verify_positions"] == 4 and graph["verify"] and bound["speculative"]
        assert physical["basis"] == "I" and physical["layout"] == "C128" and physical["protected"] == 0
        assert physical["actual_kernel"] == "gdn_window._step_window" and bound["stage_slots"] == 4
        assert all(row["codes"] == "torch.int8" and row["scale"] == "torch.float32"
                   and len(row["kernel_ptrs"]) == 4 for row in physical["layers"])
        cache = read(evidence / "draft-cache.json")
        assert {"prefill", "decode1", "decode2", "extend"} <= cache.keys()
        assert all(row["key_dtype"] == row["value_dtype"] == "torch.bfloat16"
                   and row["key_shape"][1:] == [4, 256] for row in cache.values())
        mtp = read(evidence / "mtp-weights.json")
        assert mtp["model"] == "Qwen3_5ForCausalLMMTP" and mtp["shared_embedding"] and mtp["shared_lm_head"]
        assert read(evidence / "presence.json")["presence"] == 1.5
    return {name: digest(evidence / name) for name in ("physical.json", "bound.json", "graph.json")}


def point_to(evidence, location):
    location.mkdir(parents=True, exist_ok=True)
    (evidence / "current-unit").write_text(str(location))


def check_refresh(location, prompt_tokens, num_generated, *, gate=False):
    record = location / "refresh.json"
    events = read(record)["events"] if record.is_file() else []
    if num_generated + prompt_tokens > 2048 + 128 + 12:
        assert len(events) >= 2, (location, len(events))
    if events:
        assert events[0]["source"] in ("draft_initial_decode", "draft_prefill")
        assert events[0]["history"] > 2048
        if events[0]["source"] == "draft_initial_decode":
            assert 2049 <= events[0]["history"] <= 2052
        for before, event in zip(events, events[1:]):
            assert event["source"] == "target_final_full_attention"
            assert before["next_due"] <= event["history"] <= before["next_due"] + 3
    if gate:
        assert len(events) >= 2
        event = events[1]
        assert event["target_query_position"] == event["history"] - 1
        assert event["target_committed_history"] == event["history"] and event["target_layer"] == 31
        assert 0 <= event["verify_row"] < 4 and event["logical_positions_mapped_to_draft"]
        assert read(location / "target-full.json")["verified_actual_kv_slots"]
        for suffix in ("decode1", "decode2", "extend"):
            seen = read(location / f"reads-target_refresh-{suffix}.json")
            assert seen["visible_history"] == 2048 and seen["actual_keys_and_values_equal"]
            assert seen["graph_replays"] >= 1
    return events


def gate_run(engine, mode, evidence, warm, sampler):
    point_to(evidence, evidence / "fixed-short")
    if mode != "LeapQuant":
        (evidence / "record").touch()
    try:
        output, timing = generate(engine, warm, 3, sampler, mode, cap=64, ignore_eos=True)
    finally:
        (evidence / "record").unlink(missing_ok=True)
    short = dict(output_ids=output, output_sha256=tokens_hash(output), **timing)
    save(evidence / "gate-short.json", short)
    if mode != "LeapQuant":
        prefix = read(evidence / "prefix-branches.json")
        assert prefix["layers"] == 24 and prefix["next_outputs_and_all_packed_fields_exact"]
        assert prefix["accepted_input_lengths"] == [1, 2, 3, 4]
        rounds = read(evidence / "rounds.json")["rounds"]
        assert rounds and all(row["committed"] == row["accepted_drafts"] + 1 <= 4 for row in rounds)
    if mode == "NativeF2048":
        root = evidence.parent.parent.parent
        b_gate = Path((root / "NativeB" / "gate" / "admitted").read_text().strip())
        baseline = read(b_gate / "gate-short.json")
        if output != baseline["output_ids"]:
            i = next(i for i, (a, b) in enumerate(zip(output, baseline["output_ids"])) if a != b)
            save(evidence / "short-parity-failure.json", dict(first_difference=i, full=baseline["output_ids"][i],
                 compressed=output[i]))
            raise ValueError(f"2K F differs from full-history NEXTN below its budget at token {i}")
        long_gate = evidence / "cross-2k"
        point_to(evidence, long_gate)
        count = 2048 + 320 - len(warm["ids"])
        ids, long_timing = generate(engine, warm, 3, sampler, mode, cap=count, ignore_eos=True)
        events = check_refresh(long_gate, len(warm["ids"]), len(ids), gate=True)
        save(evidence / "gate-cross.json", dict(output_sha256=tokens_hash(ids), output_tokens=len(ids),
             input_sha256=warm["prompt_sha"], selection_events=len(events), **long_timing))
    (evidence / "current-unit").unlink(missing_ok=True)


def formal_run(engine, mode, evidence, slot, gpu, protocol, tokenizer):
    jobs = jobs_for(slot, mode)
    manifest = digest(evidence / "manifest.json")
    plan = digest(ROOT / "plan.json")
    for question, seed in jobs:
        case = protocol["cases"][question]
        path = unit_path(mode, question, seed)
        result = path / "result.json"
        if not result.is_file():
            if (path / "start.json").is_file():
                save(evidence / f"retry-{question}-{seed}.json",
                     dict(previous_start_sha256=digest(path / "start.json"), resumed=utc()))
            save(path / "start.json", dict(mode=mode, question=question, seed=seed, gpu=gpu, started=utc(),
                                           plan_sha256=plan, manifest_sha256=manifest))
            save(evidence / "current.json", dict(mode=mode, question=question, seed=seed, started=utc()))
            request = evidence / "requests" / question / str(seed)
            point_to(evidence, request)
            ids, timing = generate(engine, case, seed, protocol["sampler"], mode, progress=path / "progress.json")
            selection = (check_refresh(request, len(case["ids"]), len(ids)) if mode == "NativeF2048" else None)
            save(result, dict(model="gdn", method=mode, scope="formal", question=question, seed=seed, cap=CAP,
                  gpu=gpu, prompt_count=len(case["ids"]), prompt_sha256_int64le=case["prompt_sha"],
                  protocol_sha256=digest(ROOT / "endpoint_protocol.json"), plan_sha256=plan,
                  worker_manifest_sha256=manifest, worker=str(evidence), output_ids=ids, stop_ids=list(STOPS),
                  token_sha256_int64le=tokens_hash(ids), raw_text=tokenizer.decode(ids, skip_special_tokens=True),
                  raw_text_with_special=tokenizer.decode(ids, skip_special_tokens=False),
                  selection_events=selection, **timing))
        verify_unit(path, case, mode, seed, close=True)
        (evidence / "current-unit").unlink(missing_ok=True)
        (evidence / "current.json").unlink(missing_ok=True)
        print("verified", mode, question, seed, flush=True)


def main():
    import sglang
    from sglang.srt.server_args import ServerArgs
    from transformers import AutoTokenizer
    from gdn_speed_fixture import official
    from study import QMODEL

    parser = ArgumentParser()
    parser.add_argument("slot", type=int, choices=(0, 1))
    parser.add_argument("mode", choices=("LeapQuant", "NativeB", "NativeF2048"))
    parser.add_argument("phase", choices=("gate", "formal"))
    parser.add_argument("evidence", type=Path)
    args = parser.parse_args()
    slot, mode, phase, evidence = args.slot, args.mode, args.phase, args.evidence
    assert (os.environ["TABLE1_MODE"], os.environ["TABLE1_PHASE"]) == (mode, phase)
    assert Path(os.environ["STAGE0_SPEC_EVIDENCE"]) == evidence
    gpu = checked_device(slot)
    protocol = frozen_inputs()
    install()
    flags = arguments(mode, slot, QMODEL)
    cli = ArgumentParser()
    ServerArgs.add_cli_args(cli)
    config = ServerArgs.from_cli_args(cli.parse_args(flags))
    tokenizer = AutoTokenizer.from_pretrained(QMODEL, local_files_only=True)
    assert tuple(sorted(official().stop_ids(tokenizer))) == STOPS
    save(evidence / "manifest.json", dict(slot=slot, gpu=gpu, phase=phase, mode=mode, argv=flags,
         sampler=protocol["sampler"], started=utc(), plan_sha256=digest(ROOT / "plan.json"),
         source_sha256=digest(ROOT / "SOURCE_SHA256SUMS"), resolved_target=str(QMODEL.resolve())))
    engine = sglang.Engine(server_args=config)
    try:
        info = engine.get_server_info()
        assert info["context_length"] == CONTEXT and int(info["max_total_num_tokens"]) >= CONTEXT
        warm = protocol["cases"]["aime26_01"]
        for seed in SEEDS:
            generate(engine, warm, seed, protocol["sampler"], mode, cap=16, ignore_eos=True)
            (evidence / "warmed").touch()
        assert all(read(evidence / f"seed-{seed}.json")["seed"] == seed for seed in SEEDS)
        physical = check_physical(mode, evidence, gpu)
        if phase == "gate":
            gate_run(engine, mode, evidence, warm, protocol["sampler"])
            save(evidence / "qualified.json", dict(mode=mode, slot=slot, gpu=gpu, runtime_proof=physical,
                 context=CONTEXT, actual_max_tokens=info["max_total_num_tokens"], seed_receipts=list(SEEDS)))
        else:
            gate = Path((evidence.parent.parent / "gate" / "admitted").read_text().strip())
            admitted = read(gate / "qualified.json")
            assert admitted["mode"] == mode and admitted["gpu"] == gpu
            assert flags == read(gate / "manifest.json")["argv"]
            formal_run(engine, mode, evidence, slot, gpu, protocol, tokenizer)
    finally:
        engine.shutdown()
    save(evidence / "complete.json", dict(mode=mode, slot=slot, phase=phase, gpu=gpu,
                                         jobs=len(jobs_for(slot, mode)) if phase == "formal" else 0))


if __name__ == "__mp_main__":
    install()
elif __name__ == "__main__":
    main()
