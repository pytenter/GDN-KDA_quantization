"""Audit direct four-position verification against ordinary forced decode."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
sys.path.insert(1, str(HERE.parent / "pro6000_gdn_acceptance"))
import replay as base


def run(args):
    base.configure(args.target)
    from vllm.v1.engine.llm_engine import LLMEngine
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner

    args.draft_tape = None
    trace = base.Trace(args)
    native_sample = GPUModelRunner._sample
    native_step = LLMEngine.step
    observed = []

    def sample(runner, logits, meta):
        if meta is not None:
            raise RuntimeError("An ordinary-decode audit received speculative metadata")
        requests = [trace.canonical(req) for req in runner.input_batch.req_ids]
        live = ~runner.discard_request_mask.np[:len(requests)]
        tops = logits.argmax(-1).tolist()
        values = logits.topk(2, dim=-1).values.float().tolist()
        for case, keep, top, scores in zip(requests, live, tops, values, strict=True):
            if keep:
                p = trace.committed[case]
                observed.append(dict(request_id=case, generated_tokens=p, target=args.target,
                                     prefix_sha256=trace.digest[case].hexdigest(),
                                     top1=top, top1_margin=scores[0]-scores[1]))
        return trace.observe_sample(runner, logits, meta, native_sample(runner, logits, meta))

    def step(engine, *pos, **kwargs):
        return trace.observe_commits(native_step(engine, *pos, **kwargs))

    GPUModelRunner._sample = sample
    LLMEngine.step = step
    original_steps = base.six_case.measure.STEPS
    base.six_case.measure.STEPS = args.steps
    args.precision, args.strategy, args.repeat, args.check = args.target, "A", 0, True
    try:
        base.six_case.run(args)
    finally:
        base.six_case.measure.STEPS = original_steps
        GPUModelRunner._sample = native_sample
        LLMEngine.step = native_step

    timing = base.read(args.out / "timing.json")
    assert timing["graph_replays_per_round"] == [1] * args.steps
    assert timing["active_rows"] == [[args.batch, args.batch, args.steps]]
    assert timing["per_round"] == [args.batch] * args.steps and timing["preemptions"] == 0
    keys = [(r["request_id"], r["generated_tokens"]) for r in observed]
    assert len(keys) == len(set(keys)) == sum(trace.committed.values())
    with (args.out / "ordinary-top1.jsonl").open("x") as stream:
        for row in observed:
            print(json.dumps(row, separators=(",", ":"), allow_nan=False), file=stream)
    base.write(args.out / "ordinary-proof.json", dict(
        target=args.target, rows=len(keys), requests=args.batch, steps=args.steps,
        route="ordinary one-token decode with no MTP",
        frozen_reference_sha256=sha256(args.reference.read_bytes()).hexdigest(),
        source_sha256=sha256(Path(__file__).read_bytes()).hexdigest()))


def load(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def compare(args):
    tokens = base.read(args.reference)["generated"]
    ordinary = {}
    for path in args.ordinary:
        for row in load(path):
            key = row["target"], row["request_id"], row["generated_tokens"]
            if key in ordinary:
                raise ValueError(f"Duplicate ordinary row {key}")
            ordinary[key] = row

    counts = defaultdict(Counter)
    samples, flips = {}, []
    for path in args.scores:
        for score in load(path):
            if score.get("verification", "direct") != "direct":
                continue
            target, case, p = (score[k] for k in ("target", "request_id", "generated_tokens"))
            if p < 1 or score.get("accepted") not in range(4):
                raise ValueError(f"Invalid verification row at {(case,p)}")
            proposed, verified = score["proposed"], score["target_top1"]
            if len(proposed) != 3 or len(verified) != 4:
                raise ValueError(f"Unexpected verification width at {(case,p)}")
            categories = ["all", "window_edge" if (p - 1) % 16 + 4 >= 16 else "interior"]
            if score["accepted"] == 0:
                categories.append("first_draft_rejected")
            for category in categories:
                counts[target, category]["scored_roots"] += 1
            for offset, verdict in enumerate(verified):
                # Only compare logits conditional on precisely the same prefix.
                if offset:
                    previous = p + offset - 1
                    if previous >= len(tokens[case]) or proposed[offset-1] != tokens[case][previous]:
                        break
                row = ordinary.get((target, case, p+offset))
                if row is None:
                    for category in categories:
                        counts[target, category]["missing_ordinary_positions"] += 1
                    break
                if not offset and row["prefix_sha256"] != score["prefix_sha256"]:
                    raise ValueError(f"Root prefix hash mismatch at {(target,case,p)}")
                candidate = proposed[offset] if offset < len(proposed) else None
                audit = dict(request_id=case, generated_tokens=p, candidate_index=offset,
                             ordinary_top1=row["top1"], verify_top1=verdict,
                             ordinary_top1_margin=row["top1_margin"], proposed=candidate,
                             verify_window_clock_inferred=(p-1+offset) % 16,
                             accept_decision_agrees=None if candidate is None else
                             ((candidate == row["top1"]) == (candidate == verdict)),
                             prefix_sha256=row["prefix_sha256"])
                actual_labels = categories
                if audit["verify_window_clock_inferred"] == 15:
                    actual_labels = [*categories, "writeback_position"]
                if audit["accept_decision_agrees"] is False and len(flips) < 30:
                    flips.append(dict(target=target, **audit))
                for category in actual_labels:
                    key = target, category
                    counts[key]["compared_positions"] += 1
                    counts[key]["top1_agrees"] += int(row["top1"] == verdict)
                    if candidate is not None:
                        counts[key]["candidate_decisions"] += 1
                        counts[key]["candidate_decisions_agree"] += int(audit["accept_decision_agrees"])
                    samples.setdefault(key, {})
                    samples[key].setdefault(case, audit)

    if not counts:
        raise ValueError("No direct verification rows to compare")
    result = {
        "ordinary_backend": "vLLM A, native one-token target attention",
        "verify_backend": "grouped_split_kv_16",
        "conditional_comparison": "only positions reached by the frozen ordinary continuation",
        "w16_clock": "inferred from generated token count under one-token forced commits",
        "frozen_reference_sha256": sha256(args.reference.read_bytes()).hexdigest(),
        "by_target_and_category": {
            target: {label: dict(counts[target, label], per_request_samples=len(samples.get((target, label), {})))
                     for t, label in sorted(counts) if t == target}
            for target in sorted({t for t, _ in counts})
        },
        "per_request_samples": [{"target": t, "category": label, **row}
                                for (t, label), cases in sorted(samples.items())
                                for row in cases.values()],
        "decision_change_examples": flips,
    }
    base.write(args.out, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cli = parser.add_subparsers(dest="phase", required=True)
    capture = cli.add_parser("run")
    capture.add_argument("--target", required=True, choices=("fp", "lq"))
    capture.add_argument("--reference", type=Path, required=True)
    capture.add_argument("--out", type=Path, required=True)
    capture.add_argument("--base", type=Path, default=base.BASE)
    capture.add_argument("--batch", type=int, default=32)
    capture.add_argument("--steps", type=int, default=67)
    check = cli.add_parser("compare")
    check.add_argument("--reference", type=Path, required=True)
    check.add_argument("--ordinary", type=Path, required=True, nargs="+")
    check.add_argument("--scores", type=Path, required=True, nargs="+")
    check.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    (run if args.phase == "run" else compare)(args)


if __name__ == "__main__":
    main()
