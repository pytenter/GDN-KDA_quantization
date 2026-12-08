"""Qualify and run the rotating GDN 8K batch-32 comparison."""

import argparse
import csv
from pathlib import Path
from statistics import median
import subprocess
import sys
import time

from stage0_case import HERE, LENGTH, STEPS, VARIANTS, source_hashes
from suite import digest, read, same_inputs, save, verified
from validate_stage0 import compare


GPU_UUID = "77ced253-a332-7481-b0a0-75d3237bf389"
REPEATS = (1, 2, 3)
COMPARISONS = (("shared_f", "fast_f"), ("shared_f", "full_b"), ("fast_f", "full_b"))


def point(root, variant, batch, repeat):
    phase = "smoke" if repeat == 0 else "formal"
    return root / phase / f"gdn-{LENGTH}-{variant}-b{batch}-r{repeat}"


def checked_case(path, variant, batch, repeat, refresh_path="original"):
    baseline = "fast_f" if variant == "shared_f" else variant
    receipt = verified(path, ("gdn", baseline, LENGTH, batch, repeat), repeat == 0)
    if receipt is None:
        return None
    manifest, timing = receipt
    binding = manifest["stage0_benchmark"]
    if binding["source_sha256"] != source_hashes():
        return None
    assert manifest["uuid"].removeprefix("GPU-") == GPU_UUID
    assert binding["variant"] == variant
    assert binding["draft_history_budget"] == (None if variant == "full_b" else 2048)
    assert binding["target_full_history"] and binding["target_w16"] and binding["refresh_path"] == refresh_path
    if variant == "shared_f":
        route = read(path / "stage0_kernel.json")
        assert route["implementation"] == "grouped_stage0.indexed_attention"
        assert route["source_sha256"] == binding["source_sha256"]["grouped_stage0.py"]
        assert route["capture_calls"] == [
            dict(requests=batch, packed=batch * 4, heads=16, kv_heads=4, width=2052)]
        for edge in ("before", "after"):
            graph = timing[f"selection_{edge}"]["draft_graph"]
            assert all(value == graph[field][0] for field, value in route[edge].items())
        assert all(route["after"][name] - value == STEPS for name, value in route["before"].items())
    return path, manifest, timing


def latest(root, variant, batch, repeat):
    for path in sorted(point(root, variant, batch, repeat).glob("*/"), reverse=True):
        if (receipt := checked_case(path, variant, batch, repeat)) is not None:
            return receipt
    return None


def execute(root, variant, batch, repeat, *, retrieve=latest, worker="stage0_case.py"):
    if (ready := retrieve(root, variant, batch, repeat)) is not None:
        print("REUSE", ready[0], flush=True)
        return ready
    path = point(root, variant, batch, repeat) / str(time.time_ns())
    path.parent.mkdir(parents=True, exist_ok=True)
    argv = [sys.executable, "-B", "-u", str(HERE / worker), "--out", str(path),
            "--batch", str(batch), "--repeat", str(repeat)]
    if worker == "stage0_case.py":
        argv.extend(("--variant", variant))
    if repeat == 0:
        argv.append("--check")
    print("START", path, flush=True)
    with path.with_suffix(".log").open("x") as log:
        result = subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT, check=False)
    save(path / "exit.json", dict(returncode=result.returncode, argv=argv))
    result.check_returncode()
    receipt = retrieve(root, variant, batch, repeat)
    assert receipt is not None and receipt[0] == path
    print("DONE", path, receipt[2]["tok_s"], flush=True)
    return receipt


def qualify(root):
    directory = root / "qualification"
    rollback = directory / "gdn-rollback.json"
    closure = rollback.with_suffix(".exit")
    fixture = read(rollback)
    assert closure.read_text().strip() == "0" and fixture["graph_replay"]
    assert fixture["trials"] and all(t["all_candidate_and_resumed_state_bits_exact"] for t in fixture["trials"])
    attention = directory / "stage0-attention.json"
    kernel = read(attention)
    assert kernel["uuid"].removeprefix("GPU-") == GPU_UUID
    assert [row["batch"] for row in kernel["results"]] == [2, 32]
    for row in kernel["results"]:
        assert row["graph_replays"] == 3
        for phase in row["comparisons"].values():
            ref = phase["deployed"]
            assert ref["out_max_abs"] == ref["lse_max_abs"] == 0
    reference = execute(root, "fast_f", 2, 0)[0]
    candidate = execute(root, "shared_f", 2, 0)[0]
    model = compare(reference, candidate)
    path = directory / "model-replay.json"
    save(path, model)
    assert model["qualified"], f"Model replay failed: {model['outcome']}"
    save(directory / "admission.json", dict(
        qualified=True, files={p.name: digest(p) for p in (rollback, closure, attention, path)},
        sources=source_hashes()))
    print("QUALIFIED", candidate, flush=True)


def report(root, *, variants=VARIANTS, retrieve=latest, comparisons=COMPARISONS):
    rows, records = [], {}
    for repeat in REPEATS:
        for variant in variants:
            receipt = retrieve(root, variant, 32, repeat)
            if receipt is None:
                continue
            path, manifest, timing = receipt
            before, after = timing["selection_before"], timing["selection_after"]
            row = dict(variant=variant, repeat=repeat, receipt=str(path.relative_to(root)),
                       committed=timing["committed"], seconds=timing["seconds"], tok_s=timing["tok_s"],
                       ms_per_round=timing["seconds"] * 1000 / STEPS,
                       tokens_per_request_per_round=timing["committed"] / (32 * STEPS),
                       accepted=timing["committed"] - 32 * STEPS, proposed=3 * 32 * STEPS,
                       peak_allocated_bytes=timing["peak_allocated_bytes"],
                       peak_reserved_bytes=timing["peak_reserved_bytes"],
                       target_graph_replays=STEPS, total_graph_replays=timing["graph_replays"],
                       refreshes=after["refreshes"] - before["refreshes"] if after else None,
                       manifest_sha256=digest(path / "manifest.json"), timing_sha256=digest(path / "timing.json"))
            records[variant, repeat] = manifest, timing, row
            rows.append(row)
    paired = []
    for variant, control in comparisons:
        pairs = []
        for repeat in REPEATS:
            a, b = records.get((variant, repeat)), records.get((control, repeat))
            if a is None or b is None:
                continue
            assert same_inputs(a[0], b[0]), (variant, control, repeat)
            pairs.append(dict(repeat=repeat, ratio=a[2]["tok_s"] / b[2]["tok_s"],
                              ms_per_round_delta=a[2]["ms_per_round"] - b[2]["ms_per_round"],
                              tokens_per_request_per_round_delta=a[2]["tokens_per_request_per_round"]
                              - b[2]["tokens_per_request_per_round"],
                              identical_timed_request_receipts=sum(row == b[1]["outputs"][request]
                                  for request, row in a[1]["outputs"].items())))
        paired.append(dict(variant=variant, control=control, pairs=pairs,
                           median=median(p["ratio"] for p in pairs) if pairs else None))
    metrics = ("tok_s", "ms_per_round", "tokens_per_request_per_round", "peak_reserved_bytes")
    table = {}
    for variant in variants:
        group = [row for row in rows if row["variant"] == variant]
        table[variant] = dict(n=len(group), medians={key: median(row[key] for row in group)
                              for key in metrics} if group else {})
    result = dict(gpu_uuid=GPU_UUID, model="gdn", batch=32, context=LENGTH, engine_rounds=STEPS,
                  expected=len(variants) * len(REPEATS), completed=len(rows), table=table, paired=paired)
    save(root / "summary.json", result)
    if rows:
        with (root / "timing.tmp").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        (root / "timing.tmp").replace(root / "timing.csv")
    print("VERIFIED", len(rows), "/", result["expected"], flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("phase", choices=("run", "report"))
    args = cli.parse_args()
    if args.phase == "run":
        qualify(args.root)
        for repeat in REPEATS:
            start = repeat - 1
            for variant in (*VARIANTS[start:], *VARIANTS[:start]):
                execute(args.root, variant, 32, repeat)
                report(args.root)
    else:
        report(args.root)


if __name__ == "__main__":
    main()
