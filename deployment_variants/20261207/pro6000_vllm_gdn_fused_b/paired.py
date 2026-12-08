"""Collect fresh paired FP32, shared and fused complete-draft B measurements."""

import argparse
import csv
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import time

from case import ADAPTERS, FP, FUSED, HERE, LQ, MODES, SHARED, environment, six_case
import paired_six

BATCH, STEPS = paired_six.BATCH, paired_six.STEPS
REPEATS = (1, 2, 3)
ORDERS = ((FP, SHARED, FUSED), (SHARED, FUSED, FP), (FUSED, FP, SHARED))
SAVINGS_TARGET_MS = 0.60
read, save, digest = paired_six.read, paired_six.save, six_case.digest


def protocol(manifest):
    fields = tuple(key for key in paired_six.SHARED if key != "repeat")
    return ([manifest[key] for key in (*fields, "draft_files", "strategy", "width")],
            list(manifest["inputs"].items()), manifest["config"], manifest["length_benchmark"],
            manifest["target_verifier_benchmark"], manifest["followup"], manifest["stage0_benchmark"])


def historical_reference(path):
    assert read(path / "exit.json")["returncode"] == 0
    manifest, timing = (read(path / name) for name in ("manifest.json", "timing.json"))
    assert (manifest["precision"], manifest["strategy"], manifest["batch"], manifest["repeat"]) == (
        "lq", "B", BATCH, 1)
    binding = manifest["shared_b"]
    assert binding["mode"] == SHARED and binding["shared_enabled"]
    assert timing["active_rows"] == [[BATCH, BATCH * 4, STEPS]]
    assert timing["graph_replays_per_round"] == [1] * STEPS
    return manifest


def check(path, mode, repeat, reference):
    receipt = tuple(read(path / name) for name in ("manifest.json", "timing.json"))
    _, manifest, timing = paired_six.checked(path, receipt, f"{MODES[mode]}-B", BATCH, repeat, False)
    assert protocol(manifest) == protocol(reference), (mode, "Original 32K protocol changed")
    binding = manifest["fused_b"]
    assert binding["mode"] == mode and binding["environment"] == environment(mode)
    assert binding["case_sha256"] == digest(HERE / "case.py")
    adapters = {f"{name}.py" for name in ADAPTERS}
    expected = {key: value for key, value in reference["adaptation_sha256"].items()
                if not key.startswith("._") and key not in adapters}
    assert all(manifest["adaptation_sha256"][key] == value for key, value in expected.items())
    names = () if mode == FP else ADAPTERS[:3 if mode == FUSED else 2]
    assert binding["adapter_sha256"] == {f"{name}.py": digest(LQ / f"{name}.py") for name in names}
    assert binding["environment"] == read(path / "exit.json")["environment"]
    assert timing["graph_replays"] == STEPS
    assert timing["selection_before"] is None and timing["selection_after"] is None
    return path, manifest, timing


def directory(root, mode, repeat):
    return root / "formal" / f"{mode}-b{BATCH}-r{repeat}"


def latest(root, mode, repeat, reference):
    for path in sorted(directory(root, mode, repeat).glob("*/"), reverse=True):
        if (path / "exit.json").is_file() and read(path / "exit.json")["returncode"] == 0:
            try:
                return check(path, mode, repeat, reference)
            except (AssertionError, KeyError, FileNotFoundError) as error:
                print("REJECT", path, repr(error), flush=True)
    return None


def execute(root, mode, repeat, reference):
    if (valid := latest(root, mode, repeat, reference)) is not None:
        print("RESUME", valid[0], flush=True)
        return
    path = directory(root, mode, repeat) / str(time.time_ns())
    path.parent.mkdir(parents=True, exist_ok=True)
    settings = environment(mode)
    argv = [sys.executable, "-B", "-u", str(HERE / "case.py"), "--mode", mode,
            "--out", str(path), "--batch", str(BATCH), "--repeat", str(repeat)]
    print("START", mode, repeat, path, flush=True)
    with path.with_suffix(".log").open("x") as log:
        process = subprocess.run(argv, env=dict(os.environ, **settings), stdout=log,
                                 stderr=subprocess.STDOUT, check=False)
    path.mkdir(exist_ok=True)
    save(path / "exit.json", dict(returncode=process.returncode, argv=argv, environment=settings))
    process.check_returncode()
    _, _, timing = check(path, mode, repeat, reference)
    print("DONE", mode, repeat, timing["tok_s"], flush=True)


def report(root, reference, admission):
    rows, found, timings = [], {}, {}
    for repeat in REPEATS:
        for mode in MODES:
            if (result := latest(root, mode, repeat, reference)) is None:
                continue
            path, _, timing = result
            row = dict(mode=mode, repeat=repeat, tok_s=timing["tok_s"], seconds=timing["seconds"],
                       ms_per_round=timing["seconds"] * 1000 / STEPS, committed=timing["committed"],
                       tokens_per_request_per_round=timing["committed"] / (STEPS * BATCH),
                       graph_replays=timing["graph_replays"], peak_reserved_bytes=timing["peak_reserved_bytes"],
                       receipt=str(path), manifest_sha256=digest(path / "manifest.json"),
                       timing_sha256=digest(path / "timing.json"))
            found[mode, repeat], timings[mode, repeat] = row, timing
            rows.append(row)
    pairings = []
    for repeat in REPEATS:
        if not all((mode, repeat) in found for mode in MODES):
            continue
        fp, shared, fused = (found[mode, repeat] for mode in MODES)
        shared_run, fused_run = (timings[mode, repeat] for mode in (SHARED, FUSED))
        affected = [key for key, output in shared_run["outputs"].items()
                    if fused_run["outputs"][key] != output]
        assert set(shared_run["outputs"]) == set(fused_run["outputs"])
        fp_limit_ms = fused["committed"] / fp["tok_s"] * 1000 / STEPS
        pairings.append(dict(repeat=repeat, shared_over_fp=shared["tok_s"] / fp["tok_s"],
                             fused_over_shared=fused["tok_s"] / shared["tok_s"],
                             fused_over_fp=fused["tok_s"] / fp["tok_s"],
                             saved_ms_per_round=shared["ms_per_round"] - fused["ms_per_round"],
                             fused_minus_fp_ms_per_round=fused["ms_per_round"] - fp["ms_per_round"],
                             headroom_at_fp_throughput_ms_per_round=fp_limit_ms - fused["ms_per_round"],
                             changed_lq_output_hashes_or_lengths=affected,
                             exact_lq_round_counts=shared_run["per_round"] == fused_run["per_round"]))
    table = {}
    for mode in MODES:
        points = [point for point in rows if point["mode"] == mode]
        if points:
            table[mode] = dict(n=len(points), tok_s=[p["tok_s"] for p in points],
                               median_tok_s=median(p["tok_s"] for p in points),
                               median_ms_per_round=median(p["ms_per_round"] for p in points),
                               median_tokens_per_request_per_round=median(p["tokens_per_request_per_round"] for p in points))
    summary = dict(expected=9, completed=len(rows), paired_rounds=len(pairings), context=paired_six.LENGTH,
                   batch=BATCH, steps=STEPS, table=table, target_savings_ms_per_round=SAVINGS_TARGET_MS,
                   fresh_rounds=True, orders=ORDERS, paired=pairings, qualification_sha256=digest(admission))
    if pairings:
        for name in ("shared_over_fp", "fused_over_shared", "fused_over_fp", "saved_ms_per_round",
                     "headroom_at_fp_throughput_ms_per_round"):
            values = [row[name] for row in pairings]
            summary[f"{name}_median"] = median(values)
            summary[f"{name}_range"] = [min(values), max(values)]
        summary["lq_formal_output_match"] = all(
            not p["changed_lq_output_hashes_or_lengths"] and p["exact_lq_round_counts"] for p in pairings)
    if len(pairings) == len(REPEATS):
        summary["reaches_savings_target"] = summary["saved_ms_per_round_median"] >= SAVINGS_TARGET_MS
        summary["reaches_fp_throughput"] = summary["fused_over_fp_median"] >= 1
    save(root / "summary.json", summary)
    if rows:
        pending = root / "timing.tmp"
        with pending.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        pending.replace(root / "timing.csv")
    print("VERIFIED", len(rows), "/ 9", flush=True)
    return summary


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--reference", required=True, type=Path, help="Historical shared LeapQuant-B repeat-1 receipt")
    cli.add_argument("--admission", required=True, type=Path, help="Passed independent correctness receipt")
    cli.add_argument("--report-only", action="store_true")
    args = cli.parse_args()
    admission = read(args.admission)
    assert admission["qualified"] is True, args.admission
    keys = ("verifier_sha256", "shared_kernel_sha256", "fused_kernel_sha256")
    for key, module in zip(keys, ADAPTERS):
        assert admission[key] == digest(LQ / f"{module}.py"), (module, "Admission source mismatch")
    reference = historical_reference(args.reference)
    if not args.report_only:
        for repeat, order in enumerate(ORDERS, start=1):
            for mode in order:
                execute(args.root, mode, repeat, reference)
                report(args.root, reference, args.admission)
    summary = report(args.root, reference, args.admission)
    if not args.report_only:
        assert summary["completed"] == summary["expected"]


if __name__ == "__main__":
    main()
