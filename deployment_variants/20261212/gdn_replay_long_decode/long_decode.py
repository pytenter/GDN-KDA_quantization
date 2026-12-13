"""Run one full-history B-Replay batch with the Table A launch settings."""

from argparse import ArgumentParser
from array import array
from collections import Counter
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import runner as table_a
from trace_rounds import REQUEST_PREFIX, install as install_trace


CAP = 8192
INPUT_SHA = {
    "speed8": "eead907c86a3e149920450dd426790afb90d1310c8bde7eaba762d1dc1543fbe",
    "speed32": "6491758ee473260f18f255423e5571ab0abaaa7c6903593b69d8b8bb0bd3fbed",
}


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def install():
    table_a.install()
    install_trace(Path(os.environ["REPLAY_LONG_OUTPUT"]), os.environ["REPLAY_LONG_PROFILE"] == "1")


def read_rounds(path):
    return [json.loads(row) for row in path.read_text().splitlines()]


def measure(engine, cases, rids, count):
    params = dict(temperature=0, top_k=1, top_p=1.0, sampling_seed=1,
                  max_new_tokens=count, ignore_eos=True, no_stop_trim=True)
    start = perf_counter()
    outputs = engine.generate(input_ids=[case["input_ids"] for case in cases],
                              sampling_params=params, rid=rids, stream=False)
    elapsed = perf_counter() - start
    rows = []
    for case, rid, output in zip(cases, rids, outputs, strict=True):
        info = output["meta_info"]
        ids = output["output_ids"]
        assert info["id"] == rid, (info["id"], rid)
        rows.append(dict(rid=rid, case_id=case["id"], prompt_tokens=info["prompt_tokens"],
                         output_tokens=info["completion_tokens"], output_ids=ids,
                         output_sha256=sha256(array("I", ids).tobytes()).hexdigest(),
                         finish_reason=info["finish_reason"], cached_tokens=info.get("cached_tokens"),
                         retractions=info.get("num_retractions"), verify_rounds=info.get("spec_verify_ct"),
                         accepted_drafts=info.get("spec_accepted_drafts"),
                         proposed_drafts=info.get("spec_proposed_drafts")))
    return elapsed, rows


def audit(rows, frames, cases, rids, count):
    failures = []
    for row, case in zip(rows, cases, strict=True):
        if row["prompt_tokens"] != case["prompt_tokens"]:
            failures.append("prompt length changed")
        if (row["output_tokens"] != count or len(row["output_ids"]) != count
                or (row["finish_reason"] or {}).get("type") != "length"):
            failures.append("request did not reach the requested output cap")
        if row["cached_tokens"] != 0 or row["retractions"] != 0:
            failures.append("cache reuse, retraction or missing scheduler accounting")
        if not row["verify_rounds"] or row["proposed_drafts"] != row["verify_rounds"] * 3:
            failures.append("NEXTN proposals do not match three per verify round")

    decoded = Counter()
    active_batches = Counter()
    partial_before_finishing = 0
    full = 0
    finished = set()
    positions = Counter()
    for frame in frames:
        deltas = {rid: frame["after"][rid] - frame["before"][rid] for rid in frame["ids"]}
        if any(delta < 0 for delta in deltas.values()):
            failures.append("output progress moved backwards")
        decoded.update(deltas)
        if frame["mode"] == "DECODE" and any(deltas.values()):
            live = sum(delta > 0 for delta in deltas.values())
            active_batches[live] += 1
            if not finished and (live != len(rids) or set(frame["ids"]) != set(rids)):
                partial_before_finishing += 1
            if live == len(rids):
                full += 1
                target = frame["graph"].get("verify", {})
                query_rows = frame.get("target_query_rows")
                positions[(frame["verify_positions_per_request"], query_rows,
                           target.get("graph_requests"))] += 1
                if not (frame["verify_graph"] and query_rows == 4 * live
                        and frame["verify_positions_per_request"] == 4
                        and target.get("real_requests") == target.get("graph_requests") == live):
                    failures.append("full round lost the expected target graph shape")
        finished.update(rid for rid, after in frame["after"].items() if after >= count)
    if partial_before_finishing:
        failures.append("smaller active decode batch before any request reached the cap")
    if set(decoded) != set(rids) or any(decoded[rid] != count for rid in rids):
        failures.append("scheduler token counts do not match the capped output")
    if not full:
        failures.append("no full decode rounds")
    return {"passed": not failures, "failures": sorted(set(failures)),
            "full_decode_rounds": full, "early_partial_decode_rounds": partial_before_finishing,
            "active_decode_batches": dict(active_batches), "scheduler_committed": dict(decoded),
            "full_round_target_shapes": [{"verify_positions_per_request": v, "target_query_rows": t,
                                         "graph_requests": g, "rounds": n}
                                        for (v, t, g), n in positions.items()]}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("input", choices=INPUT_SHA)
    parser.add_argument("batch", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--port", type=int, default=33792)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    args.config, args.phase, args.eager, args.mem_fraction = "B-Replay", "speed", False, 0.94
    os.environ.update(MOTIVATION_CONFIG=args.config, REPLAY_LONG_PROFILE=str(int(args.profile)),
                      REPLAY_LONG_OUTPUT=str(args.output.resolve()))

    import sglang
    import torch
    import triton
    from sglang.srt.server_args import ServerArgs

    root = Path(os.environ["MOTIVATION_ROOT"])
    model = root / "models/Qwen3.5-9B"
    device_id = os.environ["CUDA_VISIBLE_DEVICES"]
    assert torch.cuda.device_count() == 1
    props = torch.cuda.get_device_properties(0)
    assert (props.major, props.minor) == (8, 9)
    assert "GPU-" + str(props.uuid).removeprefix("GPU-") == device_id
    assert props.name in {"NVIDIA GeForce RTX 4090", "NVIDIA GeForce RTX 4090 D"}
    source = root / "inputs" / (args.input + ".json")
    assert digest(source) == INPUT_SHA[args.input]
    inputs = json.loads(source.read_bytes())
    assert 0 < args.batch <= len(inputs["cases"])
    cases = inputs["cases"][:args.batch]
    rids = [REQUEST_PREFIX + str(i) for i in range(args.batch)]
    prompt_sum = sum(c["prompt_tokens"] for c in cases)
    context = max(c["prompt_tokens"] for c in inputs["cases"] + inputs["warm"]) + CAP + 64
    # Use the selected lengths, leaving reserve for NEXTN's temporary slots.
    # SGLang can lower this to its profiled capacity; record the resolved value.
    requested_kv = max(prompt_sum + (CAP + 32) * args.batch,
                       (inputs["warm"][0]["prompt_tokens"] + 64) * args.batch)
    argv = table_a.flags(args, model, context, requested_kv, 4096)
    table_a.write(args.output / "manifest.json", dict(
        command=sys.argv, argv=argv, config="B-Replay", gpu=props.name, gpu_uuid=device_id,
        cuda=torch.version.cuda, torch=torch.__version__, sglang=sglang.__version__, triton=triton.__version__,
        sglang_source=str(Path(sglang.__file__).resolve()),
        source_sha256={name: digest(Path(__file__).with_name(name))
                       for name in ("runner.py", "long_decode.py", "trace_rounds.py")},
        checkpoint="Qwen/Qwen3.5-9B@c202236235762e1c871ad0ccb60c8ee5ba337b9a",
        model_files=json.loads((root / "ops/weight-shards.json").read_bytes()),
        input=args.input, split=inputs["split"], revision=inputs["revision"], input_manifest_sha=INPUT_SHA[args.input],
        inputs=[{key: val for key, val in case.items() if key != "input_ids"} for case in cases],
        rids=rids, batch=args.batch, max_new_tokens=CAP, ignore_eos=True, profile=args.profile,
        warmup_tokens=32, target_fp32=True, shared_native_mtp=True,
        temperature=0, top_k=1, top_p=1.0, seed=1, requested_kv_tokens=requested_kv,
    ))
    ap = ArgumentParser()
    ServerArgs.add_cli_args(ap)
    parsed = ServerArgs.from_cli_args(ap.parse_args(argv))
    install()
    stop, thread, samples = table_a.peak_monitor()
    try:
        engine = sglang.Engine(server_args=parsed)
        try:
            info = engine.get_server_info()
            internal = info["internal_states"][0]
            physical = internal["motivation"]
            pool = info["max_total_num_tokens"]
            slot_limit = internal["effective_max_running_requests_per_dp"]
            assert (physical["buffers"]["temporal"]["dtype"] == "torch.float32"
                    and physical["state_kv_dtype"] == "torch.bfloat16"
                    and physical["periodic_replay"] and not physical["snapshot"]
                    and physical["ring_length"] == 16
                    and tuple(physical["shared_mtp_weights"]) == ("torch.bfloat16", "torch.bfloat16")), physical
            table_a.write(args.output / "physical.json", dict(
                physical=physical, available_kv_tokens=pool, total_prompt_tokens=prompt_sum,
                effective_running_slots=slot_limit, memory_usage=internal["memory_usage"],
            ))
            reason = None
            if slot_limit < args.batch:
                reason = "engine_running_request_limit"
            elif pool < prompt_sum:
                reason = "profiled_kv_pool_smaller_than_batched_prompts"
            if reason:
                table_a.write(args.output / "complete.json", dict(passed=False, limit=reason))
                print("CAPACITY_REJECTED", reason, pool, prompt_sum, slot_limit, flush=True)
                return 0

            warm = inputs["warm"][0]
            if (warm["prompt_tokens"] + 64) * args.batch > pool:
                warm = json.loads((root / "inputs/gsm8k.json").read_bytes())["warm"][0]
            table_a.generate(engine, [warm] * args.batch, 32, True)
            print("FORMAL_START", args.input, args.batch, args.profile, pool, flush=True)
            elapsed, rows = measure(engine, cases, rids, CAP)
            table_a.write(args.output / "requests.json", rows)
            engine.get_server_info()
            frames = read_rounds(args.output / "rounds.jsonl")
            result = audit(rows, frames, cases, rids, CAP)
            result.update(wall_seconds=elapsed, peak_gpu_mib=max((m for _, m in samples), default=None),
                          output_tokens=sum(row["output_tokens"] for row in rows))
            table_a.write(args.output / "complete.json", result)
            print("FORMAL_END", json.dumps(result, separators=(",", ":")), flush=True)
            return 0
        finally:
            engine.shutdown()
    finally:
        stop.set()
        thread.join()


if __name__ == "__mp_main__":
    install()
elif __name__ == "__main__":
    raise SystemExit(main())
