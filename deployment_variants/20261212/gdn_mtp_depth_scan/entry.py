"""SPEED-Bench fixed-depth runner on the archived GDN deployment."""

from argparse import ArgumentParser
from array import array
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import runner
from trace_rounds import REQUEST_PREFIX


CAP = 4096
CHECK_CAP = 80
DATASETS = ("speed8", "speed32")


def read(path):
    return json.loads(path.read_text())


def digest(ids):
    return sha256(array("I", ids).tobytes()).hexdigest()


def install():
    import attention
    import check_depth
    import trace_rounds

    k, ring = map(int, (os.environ["DEPTH_K"], os.environ["DEPTH_RING"]))
    output = Path(os.environ["DEPTH_OUTPUT"])
    runner.install()
    scope = dict(route="grouped", capture=None)
    if k:
        attention.WIDTH = k + 1
        attention.SPLITS = 32
        attention.install("grouped", output, False)
        if k == 3:
            import draft_path_qualified

            draft_path_qualified.install(scope)
        else:
            import draft_path

            draft_path.install(scope, verify_width=k + 1)
    trace_rounds.install(output, False)
    check_depth.install(k, ring, output, Path(os.environ["DEPTH_REFERENCE"]), scope)


def generate(engine, rid, case, cap, k):
    params = dict(temperature=0, top_k=1, top_p=1.0, sampling_seed=1, max_new_tokens=cap,
                  ignore_eos=False, no_stop_trim=True)
    start = perf_counter()
    first = None
    for packet in engine.generate(input_ids=case["input_ids"], sampling_params=params, rid=rid, stream=True):
        now = perf_counter()
        meta = packet["meta_info"]
        n = meta["completion_tokens"]
        if n and first is None:
            first = now, n
    end = perf_counter()
    output = packet["output_ids"]
    assert first is not None and meta["id"] == rid and len(output) == n > 0
    assert meta["prompt_tokens"] == len(case["input_ids"])
    assert meta.get("cached_tokens", 0) == meta.get("num_retractions", 0) == 0
    finish = meta["finish_reason"]
    assert finish["type"] in {"stop", "length"} and (finish["type"] != "length" or n == cap)
    count = int(meta.get("spec_verify_ct") or 0)
    proposed = int(meta.get("spec_proposed_drafts") or 0)
    accepted = int(meta.get("spec_accepted_drafts") or 0)
    assert proposed == count * k and 0 <= accepted <= proposed
    assert k or count == 0
    return dict(rid=rid, input_id=case["id"], input_sha256=digest(case["input_ids"]),
                prompt_tokens=len(case["input_ids"]), output_ids=output, output_sha256=digest(output),
                output_tokens=n, finish=finish, cap=cap, verify_rounds=count, proposed=proposed, accepted=accepted,
                first_tokens=first[1], ttft_seconds=first[0]-start, seconds=end-start,
                decode_seconds=end-first[0], decode_tokens=n-first[1])


def qualified(output, k, inputs, rows, reference):
    import torch

    decisions = {}
    if not k:
        logits = torch.load(output / "native-logits.pt", weights_only=True, map_location="cpu")
        for dataset, row in rows.items():
            scores = logits[dataset][:row["output_tokens"]-1]
            assert scores.shape[0] >= k and scores.argmax(-1).tolist() == row["output_ids"][1:]
            assert scores.shape[0] >= 32, "native probe ended too shortly to qualify a fixed chain"
        return dict(passed=True, ordinary="SGLang native FP32 recurrent GDN", probes=rows)

    checks = read(output / "checks.json")
    base = read(reference / "probes.json")
    ref_logits = torch.load(reference / "native-logits.pt", weights_only=True, map_location="cpu")
    paths = read(output / "draft-replays.json")
    assert paths["split_count"] == 32 and paths["target_capture"] and paths["shape"] == k + 1
    for name, row in rows.items():
        mode, dataset = name.split("-")
        evidence = checks[row["rid"]]
        spans = Counter(item["accept_length"] for item in evidence)
        full = [a for seq in evidence for a in seq["shared_logits"]]
        assert all(r["target_shape"] == r["draft_shape"] == [1, k+1, 0] for r in evidence)
        first_fork = next((i for i, (a, b) in enumerate(zip(base[dataset]["output_ids"],
                                                          row["output_ids"]), 1) if a != b), None)
        shared = next((item for item in full if item["output_position"] == first_fork), None)
        decisions[name] = dict(
            request=row, accept_lengths=dict(spans), ring_folds=sum(seq["ring_before"][2] for seq in evidence),
            compared_logits_rows=len(full), max_relative_l2=max((r["relative_l2"] for r in full), default=None),
            first_output_fork=first_fork, first_fork_logits=shared,
        )
        if first_fork and shared is None and 1 < first_fork <= len(ref_logits[dataset])+1:
            scores = ref_logits[dataset][first_fork-2].float()
            pos = next(
                (item["target_logits"][first_fork-item["output_before"]-1] for item in evidence
                 if item["output_before"] < first_fork <= item["output_before"]+item["accept_length"]), None
            )
            best = scores.topk(2)
            decisions[name]["first_fork_logits"] = dict(
                output_position=first_fork, target=pos, native_rank_ids=best.indices.tolist(),
                native_rank_logits=best.values.tolist(), native_margin=float(best.values[0] - best.values[1]),
            )
    fixed = decisions["fixed-speed8"]
    checks_fixed = checks[fixed["request"]["rid"]]
    forced = [r["forced_column"] for r in checks_fixed if r["forced_column"] is not None]
    verified = (
        fixed["compared_logits_rows"] >= k+1
        and {1, k+1} <= fixed["accept_lengths"].keys()
        and (k == 1 or any(1 < n < k+1 for n in fixed["accept_lengths"]))
        and 1 in forced and fixed["ring_folds"] > 0
    )
    return dict(passed=verified, k=k, width=k+1, probes=decisions)


def main(args):
    import sglang
    import torch
    import triton
    from sglang.srt.server_args import ServerArgs

    root = Path(os.environ["MOTIVATION_ROOT"])
    output = args.output.resolve()
    output.mkdir(parents=True)
    k = args.depth
    ring = 32 if k == 8 else 16
    reference = args.reference.resolve()
    config = "B-Replay" if k else "A"
    os.environ.update(DEPTH_K=str(k), DEPTH_RING=str(ring), DEPTH_OUTPUT=str(output),
                      DEPTH_REFERENCE=str(reference), MOTIVATION_CONFIG=config)
    inputs = {name: read(root / f"inputs/{name}.json") for name in DATASETS}
    assert len({d["revision"] for d in inputs.values()}) == 1
    cases = [c for data in inputs.values() for c in data["cases"] + data["warm"]]
    assert all(digest(c["input_ids"]) == c["input_sha256_uint32le"] for c in cases)
    config_reference = read(root / "long-reference/manifest.json")
    props = torch.cuda.get_device_properties(0)
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (8, 9)
    assert props.name == config_reference["gpu"] == "NVIDIA GeForce RTX 4090"
    assert "GPU-" + str(props.uuid).removeprefix("GPU-") == config_reference["gpu_uuid"]
    flags = SimpleNamespace(config=config, eager=False, batch=1, mem_fraction=.94, port=33792, phase="speed")
    context = max(c["prompt_tokens"] for c in cases) + CAP + 64
    argv = runner.flags(flags, root / "models/Qwen3.5-9B", context, context + 32, 4096)
    if k:
        for key, value in (("--speculative-num-steps", k), ("--speculative-num-draft-tokens", k+1),
                           ("--linear-replayssm-cache-len", ring)):
            argv[argv.index(key)+1] = str(value)
    parser = ArgumentParser()
    ServerArgs.add_cli_args(parser)
    parsed = ServerArgs.from_cli_args(parser.parse_args(argv))
    install()
    runner.write(output / "manifest.json", dict(
        argv=argv, k=k, verify_width=k+1 if k else 0, circular_slots=ring if k else None,
        input_groups=args.datasets, cohort=args.limit, repeats=args.repeats, repeat_start=args.start,
        prompt_revision=next(iter(inputs.values()))["revision"], freeze_sha={
            d:sha256((root/f"inputs/{d}.json").read_bytes()).hexdigest() for d in DATASETS},
        gpu_uuid=config_reference["gpu_uuid"], gpu=props.name, sglang=sglang.__version__, torch=torch.__version__,
        cuda=torch.version.cuda, triton=triton.__version__, engine=str(Path(sglang.__file__).resolve()),
        model=config_reference["checkpoint"], long_reference_output=config_reference["input_manifest_sha"],
    ))
    eng = sglang.Engine(server_args=parsed)
    requests = []
    try:
        info = eng.get_server_info()
        internal, = info["internal_states"]
        physical = internal["motivation"]
        assert physical["buffers"]["temporal"]["dtype"] == "torch.float32"
        assert physical["state_kv_dtype"] == "torch.bfloat16" and not physical["snapshot"]
        assert physical["periodic_replay"] == bool(k)
        if k:
            assert physical["ring_length"] == ring
        assert info["max_total_num_tokens"] >= context
        runner.write(output / "physical.json", dict(physical=physical, capacity=info["max_total_num_tokens"]))
        warm = inputs["speed8"]["warm"][0]
        generate(eng, "warm-short", warm, 32, k)

        def request(mode, dataset, repeat, idx, cap):
            data = inputs[dataset]
            case = data["warm"][0] if mode == "warm" else data["cases"][idx]
            rid = f"{REQUEST_PREFIX}{mode}-{dataset}-{repeat}-{idx}"
            row = dict(generate(eng, rid, case, cap, k), mode=mode, dataset=dataset, repeat=repeat, index=idx)
            requests.append(row)
            runner.write(output / "requests.json", requests)
            print("REQUEST", k, mode, dataset, repeat, idx, row["output_tokens"],
                  round(row["seconds"], 3), flush=True)
            return row

        if args.phase == "qual":
            if k:
                probes = {"fixed-speed8": request("fixed", "speed8", 0, 0, CHECK_CAP)}
                for d in DATASETS:
                    probes[f"natural-{d}"] = request("natural", d, 0, 0, CHECK_CAP)
            else:
                probes = {d: request("native", d, 0, 0, CHECK_CAP) for d in DATASETS}
                runner.write(output / "probes.json", probes)
            eng.get_server_info()
            receipt = qualified(output, k, inputs, probes, reference)
            runner.write(output / "qualification.json", receipt)
            assert receipt["passed"], "fixed-depth qualification failed"
        else:
            path = root / f"results/qual-k{k}/qualification.json"
            assert read(path)["passed"]
            for d in args.datasets:
                request("warm", d, 0, 0, 32)
            for repeat in range(args.start, args.start + args.repeats):
                for d in (args.datasets if repeat % 2 == 0 else args.datasets[::-1]):
                    idx = list(range(args.limit))
                    if repeat % 2:
                        idx.reverse()
                    for i in idx:
                        request(args.phase, d, repeat, i, CAP)
                    eng.get_server_info()
                print("REPEAT_COMPLETE", k, repeat, flush=True)
        runner.write(output / "complete.json", dict(passed=True, phase=args.phase, k=k, requests=len(requests)))
    finally:
        eng.shutdown()


if __name__ == "__mp_main__":
    install()
elif __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--depth", type=int, choices=range(9), required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--phase", choices=("qual", "timing", "diag"), required=True)
    p.add_argument("--datasets", choices=DATASETS, default=list(DATASETS), nargs="+")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--limit", type=int, default=16)
    main(p.parse_args())
