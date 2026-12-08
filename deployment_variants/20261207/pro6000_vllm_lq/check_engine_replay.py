"""Compare vLLM LQ ordinary and speculative v0.30.0 diagnostic receipts."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from math import fsum, isfinite, sqrt
from pathlib import Path
import struct


def read(path):
    try:
        return json.loads(path.read_bytes())
    except (ValueError, OSError) as exc:
        raise ValueError(f"Invalid receipt {path}: {exc}") from exc


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def outputs_digest(ids):
    return sha256(struct.pack(f"<{len(ids)}I", *ids)).hexdigest()


def load_run(folder, allowed, role):
    manifest = read(folder / "manifest.json")
    timing = read(folder / "timing.json")
    trace = read(folder / "greedy_trace.json")
    kernel = read(folder / "kernel_calls.json")
    require(manifest["model"] in ("gdn", "kda") and manifest["precision"] == "lq",
            f"{role} requires a GDN or KDA LeapQuant receipt")
    require(manifest["strategy"] in allowed and manifest["diagnostic"] is True,
            f"{role} requires diagnostic strategy {allowed}")
    require(manifest["vllm"] == "0.30.0" and manifest["batch"] == 2,
            f"{role} requires vLLM 0.30.0 and actual batch 2")
    require(manifest["config"].get("logprobs_mode", "raw_logprobs") == "raw_logprobs",
            f"{role} requires the V1 raw target logprob mode")
    ids, scores = trace["token_ids"], trace["top_logprobs"]
    cases = manifest["inputs"]
    require(set(cases) == set(ids) == set(scores) == set(timing["outputs"])
            and len(cases) == manifest["batch"], f"{role} request inventory mismatch")
    require(timing["preemptions"] == 0,
            f"{role} emitted tokens while requests were preempted")
    require(timing["active_rows"] ==
            [[manifest["batch"], manifest["batch"] * manifest["width"], manifest["steps"]]],
            f"{role} timing does not show one complete real batch")
    for case in cases:
        values, token_ids, timed = scores[case], ids[case], timing["outputs"][case]
        require(len(values) == len(token_ids) and len(values) > 0,
                f"{role} {case} has incomplete emitted logprobs")
        require(all(type(token) is int and 0 <= token <= 0xFFFFFFFF for token in token_ids),
                f"{role} {case} token IDs are invalid")
        start, count = timed["start"], timed["count"]
        require(type(start) is int and 0 <= start < len(token_ids)
                and type(count) is int and start + count == len(token_ids),
                f"{role} {case} has invalid timed output range")
        require(outputs_digest(token_ids[start:]) == timed["sha256"],
                f"{role} {case} timed output digest mismatch")
        for offset, (token, probs) in enumerate(zip(token_ids, values)):
            require(isinstance(probs, dict) and 5 <= len(probs) <= 6 and str(token) in probs,
                    f"{role} {case}[{offset}] lacks the emitted token and valid top-5 support")
            require(all(i.isdecimal() and type(v) in (float, int) and isfinite(v)
                        for i, v in probs.items()),
                    f"{role} {case}[{offset}] has an invalid target logprob")
    require(sum(v["count"] for v in timing["outputs"].values()) == timing["committed"],
            f"{role} committed count mismatch")
    phase = "ordinary" if manifest["strategy"] == "A" else "verify"
    expected_step = "make_gdn_step" if manifest["model"] == "gdn" else "make_kda_step"
    events = [r for r in kernel["path_events"]
              if r.get("phase") == phase and r.get("active_rows", 0) > 0]
    require(events and all(r.get("step") == expected_step and r.get("flush") == "make_flush"
                           for r in events), f"{role} lacks active author kernel evidence")
    boundaries = sum(e.get("boundary_heads", 0) for e in events)
    require(boundaries > 0 and boundaries == sum(e.get("reset_boundary_heads", 0) for e in events),
            f"{role} did not show completed author W16 boundary writes")
    if phase == "verify":
        require({e["candidate"] for e in events} == {0, 1, 2, 3},
                f"{role} spec trace does not cover all four active candidate positions")
    return {
        "manifest": manifest, "timing": timing, "ids": ids, "scores": scores,
        "author_events": dict(phase=phase, active_calls=len(events), boundary_heads=boundaries),
        "receipt_sha256": {n: sha(folder / n) for n in (
            "manifest.json", "timing.json", "greedy_trace.json", "kernel_calls.json")},
    }


def metrics(errors):
    if not errors:
        return dict(count=0, mean_absolute=None, rmse=None, max_absolute=None, worst=None)
    worst = max(errors, key=lambda row: abs(row["candidate_minus_reference"]))
    values = [abs(row["candidate_minus_reference"]) for row in errors]
    return dict(count=len(values), mean_absolute=fsum(values) / len(values),
                rmse=sqrt(fsum(x*x for x in values) / len(values)),
                max_absolute=max(values), worst=worst)


def error(case, offset, token, r, c):
    return dict(case=case, generated_offset=offset, token_id=int(token),
                reference_logprob=r, candidate_logprob=c,
                candidate_minus_reference=c-r)


def preview(token, support):
    ranked = sorted(support, key=lambda i: (-support[i], int(i)))
    return dict(emitted_token=token, emitted_logprob=support[str(token)],
                top_logprobs={i: support[i] for i in ranked})


def compare(reference, candidate):
    ref, spec = reference["manifest"], candidate["manifest"]
    for field in ("model", "precision", "context", "batch", "uuid", "vllm", "tilelang",
                  "torch", "cuda", "author_commit", "author_source_sha256", "inputs",
                  "frozen_book_sha256", "model_files"):
        require(ref[field] == spec[field], f"Reference and candidate disagree on {field}")
    require(list(ref["inputs"]) == list(spec["inputs"]), "Input request order differs")
    runtime_paths = ["measure.py", "gdn_verify.py"]
    if ref["model"] == "kda":
        runtime_paths.append("ling_kda.py")
    for path in runtime_paths:
        require(ref["adaptation_sha256"][path] == spec["adaptation_sha256"][path],
                f"Reference and candidate used different {path}")

    all_sampled, all_shared = [], []
    timed_sampled, timed_shared = [], []
    cases = {}
    overall_overlap = Counter()
    for case, input_info in ref["inputs"].items():
        rid, cid = reference["ids"][case], candidate["ids"][case]
        rp, cp = reference["scores"][case], candidate["scores"][case]
        shared = min(len(rid), len(cid))
        divergence = next((i for i in range(shared) if rid[i] != cid[i]), None)
        prefix = shared if divergence is None else divergence
        rstart = reference["timing"]["outputs"][case]["start"]
        cstart = candidate["timing"]["outputs"][case]["start"]
        paired_start = max(rstart, cstart)
        sampled, common, overlap = [], [], Counter()
        for offset in range(prefix):
            token = str(rid[offset])
            left, right = rp[offset], cp[offset]
            point = error(case, offset, token, left[token], right[token])
            sampled.append(point)
            cur = [error(case, offset, i, left[i], right[i])
                   for i in sorted(left.keys() & right.keys(), key=int)]
            common.extend(cur)
            overlap[len(cur)] += 1
            if offset >= paired_start:
                timed_sampled.append(point)
                timed_shared.extend(cur)
        first = None
        if divergence is not None:
            first = dict(generated_offset=divergence,
                         sequence_offset=input_info["tokens"] + divergence,
                         reference=preview(rid[divergence], rp[divergence]),
                         candidate=preview(cid[divergence], cp[divergence]))
        all_sampled.extend(sampled)
        all_shared.extend(common)
        overall_overlap.update(overlap)
        cases[case] = dict(
            reference_emitted=len(rid), candidate_emitted=len(cid),
            common_observed_length=shared, identical_prefix=prefix,
            first_divergence=first, paired_timing_start=paired_start,
            identical_prefix_in_both_timing_windows=max(0, prefix - paired_start),
            sampled_logprob_error=metrics(sampled), shared_support_logprob_error=metrics(common),
            shared_support_size_histogram=dict(sorted(overlap.items())),
        )
    summary = dict(
        model=ref["model"], prompt_length=ref["context"], batch=ref["batch"],
        strategies=[ref["strategy"], spec["strategy"]],
        author_commit=ref["author_commit"],
        matching_rule="compare at equal generated offsets only while the preceding and emitted tokens match",
        identical_to_end_of_shorter=all(row["first_divergence"] is None for row in cases.values()),
        first_divergence=min(
            ({**row["first_divergence"], "case": case} for case, row in cases.items()
             if row["first_divergence"] is not None),
            key=lambda row: (row["generated_offset"], row["case"]), default=None,
        ),
        all_requests_have_timed_prefix_overlap=all(
            row["identical_prefix_in_both_timing_windows"] > 0 for row in cases.values()),
        sampled_logprob_error=metrics(all_sampled),
        shared_support_logprob_error=metrics(all_shared),
        timed_sampled_logprob_error=metrics(timed_sampled),
        timed_shared_support_logprob_error=metrics(timed_shared),
        shared_support_size_histogram=dict(sorted(overall_overlap.items())),
        author_events=dict(reference=reference["author_events"], candidate=candidate["author_events"]),
        receipts=dict(reference=reference["receipt_sha256"], candidate=candidate["receipt_sha256"]),
        requests=cases,
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ordinary", type=Path, required=True, help="LQ-A diagnostic folder")
    parser.add_argument("--speculative", type=Path, required=True, help="LQ-B or LQ-F diagnostic folder")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--require-equal", action="store_true",
                        help="Gate on identical prefixes and positive timed overlap in both requests")
    parser.add_argument("--max-absolute-logprob-error", type=float,
                        help="Optional gate on the shared-support raw logp error in both timing windows")
    args = parser.parse_args()
    if args.max_absolute_logprob_error is not None:
        require(isfinite(args.max_absolute_logprob_error) and args.max_absolute_logprob_error >= 0,
                "The optional logprob tolerance must be finite and nonnegative")
    ref = load_run(args.ordinary, ("A",), "reference")
    spec = load_run(args.speculative, ("B", "F"), "candidate")
    summary = compare(ref, spec)
    errors = summary["timed_shared_support_logprob_error"]
    failures = []
    if args.require_equal:
        if not summary["identical_to_end_of_shorter"]:
            failures.append("emitted_token_divergence")
        if not summary["all_requests_have_timed_prefix_overlap"]:
            failures.append("missing_timed_prefix_overlap")
    if args.max_absolute_logprob_error is not None:
        if not errors["count"] or errors["max_absolute"] > args.max_absolute_logprob_error:
            failures.append("timed_shared_support_logprob_error")
    summary["gate"] = dict(require_equal=args.require_equal,
                           max_absolute_logprob_error=args.max_absolute_logprob_error,
                           failures=failures)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
