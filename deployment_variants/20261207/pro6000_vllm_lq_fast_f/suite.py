"""Serial, resumable qualification and matched 4K/8K batch-32 timing."""

import argparse
import csv
import fcntl
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
import time

from run_case import HERE, BASELINE, VARIANTS, measure, read


MODELS = ("gdn", "kda")
LENGTHS = (4096, 8192)
STEPS = measure.STEPS


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    measure.save(path, data)


def matching_source(manifest, model, variant):
    names = ["measure.py", "gdn_verify.py"]
    if model == "kda":
        names.extend(("ling_kda.py", "kda_mla_graph.py"))
    if variant != "full_b":
        names.extend(("rift_vllm.py", "rift_indices.py", "rift_indexed_attention.py"))
    if any(manifest["adaptation_sha256"].get(name) != digest(BASELINE / name) for name in names):
        return False
    active = ["run_case.py"]
    if variant == "fast_f":
        active.extend(p.name for p in HERE.glob("*.py") if p.name.startswith(("fast_rift", "draft_cudagraph", "grouped_draft_attention")))
    return all(manifest["followup"]["files"].get(name) == digest(HERE / name) for name in active)


def directory(root, case, check):
    model, variant, length, batch, repeat = case
    return root / ("smoke" if check else "formal") / f"{model}-{length}-{variant}-b{batch}-r{repeat}"


def verified(folder, case, check):
    if not (folder / "exit.json").is_file() or read(folder / "exit.json")["returncode"] != 0:
        return None
    manifest, timing = (read(folder / name) for name in ("manifest.json", "timing.json"))
    model, variant, length, batch, repeat = case
    protocol = (manifest["model"], manifest["followup"]["variant"], manifest["context"],
                manifest["batch"], manifest["repeat"], manifest["followup"]["qualification"])
    assert protocol == (*case, check) and manifest["precision"] == "lq"
    if not matching_source(manifest, model, variant):
        return None
    assert timing["active_rows"] == [[batch, batch * 4, STEPS]] and timing["preemptions"] == 0
    assert timing["graph_replays_per_round"] == [4 if variant == "fast_f" else 1] * STEPS
    assert timing["committed"] == sum(timing["per_round"]) == sum(x["count"] for x in timing["outputs"].values())
    assert timing["seconds"] > 0 and timing["committed"] / timing["seconds"] == timing["tok_s"]
    if model == "kda":
        assert (folder / "target_mla_graph.json").is_file()
    if check:
        assert (folder / "model_replay.json").is_file()
    if variant != "full_b":
        first, last = timing["selection_before"], timing["selection_after"]
        assert last["budget"] == 2048 and last["refreshes"] > first["refreshes"]
        assert last["dense_decode_reads"] == first["dense_decode_reads"]
    return manifest, timing


def latest(root, case, check):
    for attempt in sorted(directory(root, case, check).glob("*/"), reverse=True):
        result = verified(attempt, case, check)
        if result:
            return attempt, *result
    return None


def execute(root, case, check):
    existing = latest(root, case, check)
    if existing:
        print("REUSE", existing[0], flush=True)
        return True
    model, variant, length, batch, repeat = case
    point = directory(root, case, check)
    point.mkdir(parents=True, exist_ok=True)
    folder = point / str(time.time_ns())
    log = folder.with_suffix(".log")
    argv = [sys.executable, "-B", "-u", str(HERE / "run_case.py"), "--model", model,
            "--variant", variant, "--length", str(length), "--batch", str(batch),
            "--repeat", str(repeat), "--out", str(folder)]
    if check:
        argv.append("--check")
    print("START", folder, flush=True)
    with log.open("x") as stream:
        result = subprocess.run(argv, stdout=stream, stderr=subprocess.STDOUT, check=False)
    folder.mkdir(exist_ok=True)
    save(folder / "exit.json", dict(returncode=result.returncode, argv=argv, log=str(log)))
    proof = verified(folder, case, check)
    status = "DONE" if proof else ("SUPERSEDED" if result.returncode == 0 else "FAILED")
    print(status, folder, proof[1]["tok_s"] if proof else result.returncode, flush=True)
    return proof is not None


def same_inputs(a, b):
    keys = ("model", "uuid", "context", "batch", "repeat", "steps", "warm_min", "max_new_tokens",
            "precision", "vllm", "tilelang", "torch", "cuda", "author_commit", "author_source_sha256",
            "config", "model_files", "draft_files", "frozen_book_sha256")
    return all(a[key] == b[key] for key in keys) and list(a["inputs"].items()) == list(b["inputs"].items())


def eager_qualification(root, old_path, fast_path):
    # In this Ling case the new reduction can change draft acceptance without
    # changing target tokens. Qualify that separately with identical grouped
    # math in eager and graph, plus exact live index mapping checks.
    for folder in sorted((root / "qualification" / "kda-4096-draft-eager").glob("*/"), reverse=True):
        comparison, closure = folder / "comparison.json", folder / "exit.json"
        if not comparison.is_file() or not closure.is_file() or read(closure)["returncode"] != 0:
            continue
        evidence = read(comparison)
        if not evidence["qualified"] or (evidence["model"], evidence["context"], evidence["batch"]) != ("kda", 4096, 2):
            continue
        paths = {"old": old_path, "graph": fast_path, "eager": folder}
        if any(Path(evidence["originals"][v]["path"]) != paths[v] or not all(
                digest(paths[v] / file) == expected
                for file, expected in evidence["originals"][v]["sha256"].items()) for v in paths):
            continue
        checks = evidence["comparison"]
        if (checks["eager_verified_actual_fused_indices"] == STEPS * 3
                and checks["graph_vs_eager_selection_receipts_identical"]
                and all(x is None for x in checks["graph_vs_eager_first_differences"].values())
                and all(row["compared"] > 0 and row["first_differing_token"] is None
                        for row in checks["old_vs_eager_flat"].values())):
            return dict(receipt=str(comparison.relative_to(root)), sha256=digest(comparison),
                        old_vs_grouped_acceptance=checks["old_vs_eager_first_acceptance"])
    return None


def qualify(root, model, length):
    checks = {v: latest(root, (model, v, length, 2, 0), True) for v in VARIANTS}
    rollback = root / "qualification" / f"{model}-rollback.json"
    rollback_exit = rollback.with_suffix(".exit")
    if not all(checks.values()) or not rollback.is_file() or not rollback_exit.is_file():
        return False
    assert rollback_exit.read_text().strip() == "0"
    fixture = read(rollback)
    assert fixture["graph_replay"] and all(t["all_candidate_and_resumed_state_bits_exact"] for t in fixture["trials"])
    old_path, old_manifest, old_timing = checks["old_f"]
    fast_path, fast_manifest, fast_timing = checks["fast_f"]
    assert same_inputs(old_manifest, fast_manifest) and same_inputs(checks["full_b"][1], fast_manifest)
    left, right = (read(p / "model_replay.json") for p in (old_path, fast_path))
    differing = {key: next((i for i, (a, b) in enumerate(zip(left[key], right[key])) if a != b), None)
                 for key in left}
    equal = all(left[key] == right[key] for key in left)
    old_selection, fast_selection = (t["selection_after"]["last_refresh"] for t in (old_timing, fast_timing))
    same_selection = all(old_selection[k] == fast_selection[k] for k in ("query_position", "selected_sha256"))
    eager = eager_qualification(root, old_path, fast_path) if (model, length) == ("kda", 4096) and not equal else None
    result = dict(model=model, context=length, qualified=same_selection and (equal or eager is not None),
                  commit_and_accepted_replay_exact=equal, first_differing_round=differing,
                  grouped_eager_graph_control=eager, last_selection_exact=same_selection, rounds=STEPS,
                  accepted_histogram={str(k): sum(x == k for r in right["accepted_per_round"] for x in r.values())
                                      for k in range(4)},
                  author_rollback_sha256=digest(rollback),
                  receipts={v: str(checks[v][0].relative_to(root)) for v in VARIANTS})
    save(root / "qualification" / f"{model}-{length}-model.json", result)
    print("QUALIFIED" if result["qualified"] else "DIVERGED", model, length, result, flush=True)
    return result["qualified"]


def report(root):
    rows, paired, tables = [], [], []
    for model in MODELS:
        for length in LENGTHS:
            scope = {v: {} for v in VARIANTS}
            for repeat in (1, 2, 3):
                for variant in VARIANTS:
                    c = (model, variant, length, 32, repeat)
                    receipt = latest(root, c, False)
                    row = dict(model=model, context=length, batch=32, variant=variant, repeat=repeat, status="missing")
                    if receipt:
                        folder, manifest, timing = receipt
                        before, after = timing["selection_before"], timing["selection_after"]
                        row.update(status="ok", receipt=str(folder.relative_to(root)), tok_s=timing["tok_s"],
                                   seconds=timing["seconds"], committed=timing["committed"],
                                   ms_per_round=timing["seconds"] * 1000 / STEPS,
                                   commits_per_round_request=timing["committed"] / (32 * STEPS),
                                   accepted=timing["committed"] - 32 * STEPS,
                                   peak_reserved_bytes=timing["peak_reserved_bytes"],
                                   peak_allocated_bytes=timing["peak_allocated_bytes"],
                                   refreshes=after["refreshes"] - before["refreshes"] if after else None)
                        scope[variant][repeat] = manifest, timing, row
                    elif (attempts := sorted(directory(root, c, False).glob("*/exit.json"))):
                        exit_note = read(attempts[-1])
                        row.update(status="failed" if exit_note["returncode"] else "superseded",
                                   receipt=str(attempts[-1].parent.relative_to(root)))
                    rows.append(row)
            for variant, reference in (("fast_f", "old_f"), ("fast_f", "full_b"), ("old_f", "full_b")):
                pairs = []
                for i in (1, 2, 3):
                    a, b = scope[variant].get(i), scope[reference].get(i)
                    if a and b and same_inputs(a[0], b[0]):
                        pairs.append(dict(repeat=i, ratio=a[1]["tok_s"] / b[1]["tok_s"],
                                          output_hashes_equal=all(a[1]["outputs"][k] == b[1]["outputs"][k]
                                                                  for k in a[1]["outputs"])))
                paired.append(dict(model=model, context=length, variant=variant, reference=reference,
                                   n=len(pairs), median=median(n["ratio"] for n in pairs) if len(pairs) == 3 else None,
                                   pairs=pairs))
            tables.append(dict(model=model, context=length, variants={
                v: dict(n=len(values), median_tok_s=median(x[2]["tok_s"] for x in values.values())
                        if len(values) == 3 else None) for v, values in scope.items()}))
    result = dict(expected=36, completed=sum(x["status"] == "ok" for x in rows), tables=tables, paired=paired)
    save(root / "summary.json", result)
    with (root / "timing.tmp").open("w", newline="") as file:
        writer = csv.DictWriter(file, list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)
    (root / "timing.tmp").replace(root / "timing.csv")
    print("VERIFIED", result["completed"], "/", result["expected"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("phase", choices=("baseline-check", "qualify", "formal", "report"))
    parser.add_argument("--model", choices=MODELS, nargs="+", default=MODELS)
    parser.add_argument("--length", type=int, choices=LENGTHS, nargs="+", default=LENGTHS)
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    if args.phase == "report":
        report(args.root)
        return
    with (args.root / "gpu.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.phase != "formal":
            variants = VARIANTS if args.phase == "qualify" else VARIANTS[:2]
            for length in args.length:
                for model in args.model:
                    for variant in variants:
                        execute(args.root, (model, variant, length, 2, 0), check=True)
                    if args.phase == "qualify":
                        qualify(args.root, model, length)
        else:
            frames = read(args.root / "qualification" / "fast-indices.json")
            assert all(frames[model]["frames"] for model in args.model)
            for length in args.length:
                for model in args.model:
                    if not qualify(args.root, model, length):
                        print("BLOCKED", model, length, "model replay and rollback gate", flush=True)
                        continue
                    for repeat in (1, 2, 3):
                        offset = (repeat - 1) if length == 4096 else (3 - repeat)
                        for variant in VARIANTS[offset:] + VARIANTS[:offset]:
                            execute(args.root, (model, variant, length, 32, repeat), check=False)
                            report(args.root)


if __name__ == "__main__":
    main()
