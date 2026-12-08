"""Qualify and time fresh, interleaved Ling B / old F / optimized F pairs."""

import argparse
import csv
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import median
import subprocess
import sys
import time

from optimized_case import HERE, BATCH64, read, source_hashes, validate_decode
from diagnose_round import flatten

sys.path.insert(1, str(BATCH64))
import matrix as batch64


LENGTHS = (4096, 8192)
ARMS = ("full_b", "old_f", "optimized_f")
STEPS, BATCH = 64, 64
MATCH = ("model", "context", "batch", "precision", "uuid", "gpu", "vllm", "tilelang", "torch", "cuda",
         "author_commit", "author_source_sha256", "config", "width", "steps", "warm_min", "max_new_tokens",
         "inputs", "model_files", "draft_files", "frozen_book_sha256", "adaptation_sha256", "prefill_policy")


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def success(path):
    assert read(path / "exit.json")["returncode"] == 0, path


def readiness(args):
    for path in (args.fixed, args.rollback, *(args.chains / arm for arm in ("original", "grouped", "scalar_chain"))):
        success(path)
    fixed = read(args.fixed / "fixed_input_shadow.json")
    assert fixed["fresh_and_archived_fast_rounds_exact"] and fixed["old_and_archived_fast_flat_exact"]
    assert fixed["observation_count"] >= 3 and all(
        s["indices_exact"] and s["graph_captured"] and s["graph_vs_eager_kv"]["exact"] and
        s["graph_vs_eager_logits"]["exact"] for s in fixed["samples"])
    original, grouped, scalar = (read(args.chains / arm / "chain.json")
                                 for arm in ("original", "grouped", "scalar_chain"))
    assert all(r["preceding_commits_exact"] for r in (original, grouped, scalar))
    assert scalar["observed_verified"] == original["observed_verified"] != grouped["observed_verified"]
    for a, b, c in zip(original["candidates"], grouped["candidates"], scalar["candidates"]):
        assert a["attention"]["logical_sha256"] == b["attention"]["logical_sha256"] == c["attention"]["logical_sha256"]
        assert (a["token"], a["sampled_hidden_sha256"]) == (c["token"], c["sampled_hidden_sha256"])
    assert original["candidates"][0]["attention"]["per_request_cache_sha256"] == grouped["candidates"][0]["attention"]["per_request_cache_sha256"]
    rollback = read(args.rollback / "gpu.json")
    assert rollback["model"] == "Ling-3.0-tiny" and rollback["graph_replay"] and len(rollback["trials"]) == 4
    assert any(t["cuda_graph_replay"] for t in rollback["trials"])
    assert all(t["all_candidate_and_resumed_state_bits_exact"] for t in rollback["trials"])

    rank_results = {}
    for length in LENGTHS:
        case = args.refresh / str(length)
        success(case)
        validate_decode(case, 2, True)
        manifest = read(case / "manifest.json")
        validate_sources = manifest["optimized_f"]
        assert validate_sources["checking"] and validate_sources["source_sha256"] == source_hashes()
        graph = read(args.prior_graph / f"qualification/kda-{length}-model.json")
        original_receipt = args.prior_graph / graph["receipts"]["fast_f"]
        assert manifest["inputs"] == read(original_receipt / "manifest.json")["inputs"]
        reference = args.refresh_control / str(length)
        success(reference)
        control = read(reference / "manifest.json")
        assert control["optimized_f"]["decode_refresh"] == "original_two_scan_control"
        assert control["optimized_f"]["source_sha256"] == source_hashes()
        assert control["refresh_control_sha256"] == batch64.sha(HERE / "check_refresh_control.py")
        assert all(manifest[name] == control[name] for name in MATCH)
        a, b = (read(p / "model_replay.json") for p in (case, reference))
        per_request_a, per_request_b = flatten(a), flatten(b)
        assert per_request_a.keys() == per_request_b.keys()
        assert all(all(x == y for x, y in zip(tokens, per_request_b[request]))
                   for request, tokens in per_request_a.items()), length
        assert a["warm_frames"] == b["warm_frames"]
        rank = read(case / "refresh_kernel.json")
        control_rank = read(reference / "refresh_kernel.json")
        changed = next((i for i, (x, y) in enumerate(zip(a["timed_frames"], b["timed_frames"])) if x != y), None)
        divergence_before_refresh = None
        if changed is not None:
            # The same-input shadow checks below cover every actual refresh.
            # Permit a cross-run acceptance difference only if it predates
            # either ranker running and preserves every common output token.
            latest = max(max(map(len, flatten(dict(warm_frames=r["warm_frames"],
                                                   timed_frames=r["timed_frames"][:changed+1])).values()))
                         for r in (a, b))
            divergence_before_refresh = length + latest < min(rank["shadow_histories"] + control_rank["shadow_histories"])
            assert divergence_before_refresh, length
        rank_results[length] = dict(receipt=str(case), exact_runtime_refreshes=rank["shadow_exact"],
                                    control=str(reference), actual_replay_exact=a == b,
                                    first_round_difference=changed, difference_precedes_refresh=divergence_before_refresh,
                                    common_output_prefix_exact=True,
                                    lengths=[[len(per_request_a[r]), len(per_request_b[r])] for r in per_request_a])
    files = (args.fixed / "fixed_input_shadow.json", args.rollback / "gpu.json",
             *(args.chains / arm / "chain.json" for arm in ("original", "grouped", "scalar_chain")),
             *(root / str(n) / name for root in (args.refresh, args.refresh_control) for n in LENGTHS
               for name in ("manifest.json", "model_replay.json", "refresh_kernel.json")))
    return dict(qualified=True, proofs={str(p): batch64.sha(p) for p in files}, refresh=rank_results)


def references(root):
    refs = {}
    for line in (root / "index.jsonl").read_text().splitlines():
        row = json.loads(line)
        if (row["status"], row["model"], row["precision"], row["strategy"], row["repeat"]) != (
                "accepted", "kda", "lq", "B", 1):
            continue
        path = root / row["receipt"] / "manifest.json"
        assert batch64.sha(path) == row["manifest_sha256"]
        refs[row["context"]] = (read(path), row["manifest_sha256"])
    assert set(refs) == set(LENGTHS)
    return refs


def verify_case(row, root, reference):
    length, arm, repeat = key(row)
    path, log = (root / row[name] for name in ("receipt", "log"))
    success(path)
    manifest, timing = [read(path / name) for name in ("manifest.json", "timing.json")]
    strategy = "B" if arm == "full_b" else "F"
    assert (manifest["context"], manifest["strategy"], manifest["repeat"], manifest["diagnostic"]) == (
        length, strategy, repeat, False)
    for name in MATCH:
        assert manifest[name] == reference[name], f"Mismatched protocol field {name}"
    assert list(manifest["inputs"]) == list(reference["inputs"]), "prompt ordering changed"
    if arm == "optimized_f":
        assert manifest["optimized_f"]["source_sha256"] == source_hashes()
        assert not manifest["optimized_f"]["checking"]
        validate_decode(path, BATCH, False)
        start, finish = timing["selection_before"], timing["selection_after"]
        assert finish["refreshes"] > start["refreshes"]
    else:
        batch64.validate(path, log, ("kda", length, strategy, "lq", repeat))
    rounds = timing["per_round"]
    assert len(rounds) == STEPS and all(BATCH <= v <= 4*BATCH for v in rounds)
    assert set(timing["outputs"]) == set(reference["inputs"])
    assert sum(rounds) == timing["committed"] == sum(row["count"] for row in timing["outputs"].values())
    assert isfinite(timing["seconds"]) and timing["seconds"] > 0
    assert isclose(timing["tok_s"], timing["committed"] / timing["seconds"], rel_tol=1e-12)
    lines = log.read_text(errors="replace").splitlines()
    start, = [i for i, line in enumerate(lines) if line == "CLOCK_START"]
    end, = [i for i, line in enumerate(lines) if line.startswith("DONE ")]
    assert start < end and not any("JIT compilation" in l or "Autotuning kernel" in l for l in lines[start+1:end])
    return {name: batch64.sha(path / name) for name in ("manifest.json", "timing.json", "target_mla_graph.json", "state_path.json")}


def key(row):
    return row["context"], row["arm"], row["repeat"]


def read_index(path):
    if not path.exists():
        return {}
    return {key(row): row for row in map(json.loads, path.read_text().splitlines())}


def run_one(root, length, arm, repeat, base, reference):
    label = f"kda-{length}-b64-{arm}-r{repeat}"
    path = root / "cases" / label / str(time.time_ns())
    path.parent.mkdir(parents=True, exist_ok=True)
    log = path.with_suffix(".log")
    command = [sys.executable, "-B", "-u"]
    if arm == "optimized_f":
        command += [str(HERE / "optimized_case.py"), "--batch", "64"]
    else:
        command += [str(BATCH64 / "kda_case.py"), "--precision", "lq",
                    "--strategy", "B" if arm == "full_b" else "F"]
    command += ["--length", str(length), "--repeat", str(repeat), "--base", str(base), "--out", str(path)]
    print("START", label, flush=True)
    with log.open("x") as f:
        result = subprocess.run(command, stdout=f, stderr=subprocess.STDOUT, check=False)
    path.mkdir(exist_ok=True)
    save(path / "exit.json", dict(argv=command, returncode=result.returncode))
    row = dict(context=length, repeat=repeat, arm=arm, receipt=str(path.relative_to(root)),
               log=str(log.relative_to(root)), returncode=result.returncode)
    try:
        row.update(files=verify_case(row, root, reference), status="accepted")
    except (AssertionError, KeyError, ValueError, OSError) as exc:
        tail = log.read_text(errors="replace").splitlines()[-12:]
        row.update(status="failed", detail=repr(exc), tail=tail)
    print(row["status"].upper(), label, row.get("detail", ""), flush=True)
    return row


def summarize(root, outcomes):
    data, paired, manifest = {}, [], {}
    for sample, row in sorted(outcomes.items()):
        if row["status"] != "accepted":
            continue
        path = root / row["receipt"]
        assert all(batch64.sha(path / name) == expected for name, expected in row["files"].items())
        timing = read(path / "timing.json")
        manifest[sample] = timing["outputs"]
        refreshes = timing["selection_after"]["refreshes"] - timing["selection_before"]["refreshes"] if timing["selection_before"] else 0
        data[sample] = dict(context=sample[0], arm=sample[1], repeat=sample[2], batch=BATCH,
                            seconds=timing["seconds"], committed=timing["committed"], tok_s=timing["tok_s"],
                            ms_per_round=timing["seconds"]*1000/STEPS, commits_per_request_round=timing["committed"]/(STEPS*BATCH),
                            accepted_drafts=timing["committed"]-STEPS*BATCH, proposed_drafts=3*STEPS*BATCH,
                            refreshes=refreshes, peak_allocated_bytes=timing["peak_allocated_bytes"],
                            peak_reserved_bytes=timing["peak_reserved_bytes"], receipt=row["receipt"])
    comparisons = (("optimized_f", "full_b"), ("optimized_f", "old_f"), ("old_f", "full_b"))
    for length in LENGTHS:
        for repeat in (1, 2, 3):
            for candidate, baseline in comparisons:
                a, b = (length, candidate, repeat), (length, baseline, repeat)
                if a not in data or b not in data:
                    continue
                pa, pb = data[a], data[b]
                identical = sum(v == manifest[b][case] for case, v in manifest[a].items())
                paired.append(dict(context=length, repeat=repeat, candidate=candidate, baseline=baseline,
                                   throughput_ratio=pa["tok_s"]/pb["tok_s"],
                                   round_ms_saved=pb["ms_per_round"]-pa["ms_per_round"],
                                   commits_per_request_round_delta=pa["commits_per_request_round"]-pb["commits_per_request_round"],
                                   exactly_matching_timed_token_segments=identical))
    if data:
        with (root / "timing.csv").open("w", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=list(next(iter(data.values()))))
            writer.writeheader()
            writer.writerows(data.values())
    (root / "paired.jsonl").write_text("".join(json.dumps(row) + "\n" for row in paired))
    summary = dict(batch=BATCH, rounds_per_case=STEPS, accepted=len(data), planned=18, measurements=[], paired=[])
    for length in LENGTHS:
        for arm in ARMS:
            numbers = [metrics for (n, a, _), metrics in data.items() if (n, a) == (length, arm)]
            if numbers:
                summary["measurements"].append(dict(context=length, arm=arm, n=len(numbers), **{
                    name: median(row[name] for row in numbers) for name in
                    ("tok_s", "ms_per_round", "commits_per_request_round", "refreshes", "peak_allocated_bytes")}))
        for candidate, baseline in comparisons:
            rows = [r for r in paired if (r["context"], r["candidate"], r["baseline"]) == (length, candidate, baseline)]
            if rows:
                ratios = [r["throughput_ratio"] for r in rows]
                summary["paired"].append(dict(context=length, candidate=candidate, baseline=baseline, n=len(ratios),
                                              median=median(ratios), range=[min(ratios), max(ratios)], rounds=ratios,
                                              median_ms_saved=median(r["round_ms_saved"] for r in rows)))
    save(root / "summary.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("phase", choices=("qualify", "formal", "report"))
    for name in ("base", "prior-batch64", "prior-graph", "fixed", "rollback", "chains", "refresh", "refresh-control"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--retry-failed", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    journal = root / "index.jsonl"
    outcomes = read_index(journal)
    if args.phase == "report":
        summarize(root, outcomes)
        return
    for option in ("prior_batch64", "prior_graph", "fixed", "rollback", "chains", "refresh", "refresh_control"):
        if getattr(args, option) is None:
            parser.error(f"--{option.replace('_', '-')} is required for {args.phase}")
    proof = readiness(args)
    refs = references(args.prior_batch64)
    save(root / "manifest.json", dict(gpu=batch64.UUID, batch=BATCH, steps=STEPS, input_ref={
        n: dict(manifest_sha256=sha, inputs=m["inputs"]) for n, (m, sha) in refs.items()},
        qualification=proof, source_sha256=source_hashes(),
        arms=ARMS, repeats=[1, 2, 3], clocks="decode wall clock, synchronized before and after"))
    if args.phase == "qualify":
        print("QUALIFIED", flush=True)
        return
    for repeat in (1, 2, 3):
        for context_index, length in enumerate(LENGTHS):
            reference = refs[length][0]
            shift = (repeat - 1 + context_index) % len(ARMS)
            for arm in ARMS[shift:] + ARMS[:shift]:
                sample = length, arm, repeat
                existing = outcomes.get(sample)
                if existing and existing["status"] == "accepted":
                    assert verify_case(existing, root, reference) == existing["files"]
                    print("RESUME", *sample, flush=True)
                    continue
                if existing and not args.retry_failed:
                    raise RuntimeError(f"Inspect recorded failure at {existing['log']}")
                row = run_one(root, *sample, args.base or batch64.BASE, reference)
                batch64.append_receipt(journal, row)
                outcomes[sample] = row
                summarize(root, outcomes)
                if row["status"] != "accepted":
                    raise RuntimeError(f"Inspect {row['log']}")
    assert len(outcomes) == 18 and all(r["status"] == "accepted" for r in outcomes.values())


if __name__ == "__main__":
    main()
