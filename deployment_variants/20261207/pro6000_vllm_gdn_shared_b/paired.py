"""Run and verify an interleaved 32K FP32/LeapQuant/shared LeapQuant B comparison."""

import argparse
import csv
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import time

from case import HERE, MODES, six_case
import paired_six


BATCH = paired_six.BATCH
STEPS = paired_six.STEPS
REPEATS = (1, 2, 3)
FP, OLD, SHARED = MODES
ORDERS = ((FP, OLD, SHARED), (OLD, SHARED, FP), (SHARED, FP, OLD))
SAVINGS_TARGET_MS = 1.83
read, save, digest = paired_six.read, paired_six.save, six_case.digest


def protocol(manifest):
    fields = tuple(key for key in paired_six.SHARED if key != "repeat")
    return ([manifest[key] for key in (*fields, "draft_files", "strategy", "width")],
            list(manifest["inputs"].items()), manifest["config"], manifest["length_benchmark"],
            manifest["target_verifier_benchmark"], manifest["followup"], manifest["stage0_benchmark"])


def check(path, mode, repeat, reference):
    receipt = tuple(read(path / name) for name in ("manifest.json", "timing.json"))
    _, manifest, timing = paired_six.checked(path, receipt, f"{MODES[mode]}-B", BATCH, repeat, False)
    assert protocol(manifest) == protocol(reference), (mode, "Original 32K protocol changed")
    binding = manifest["shared_b"]
    assert binding["mode"] == mode and binding["shared_enabled"] == (mode == SHARED)
    assert binding["case_sha256"] == digest(HERE / "case.py")
    expected = {k: v for k, v in reference["adaptation_sha256"].items() if not k.startswith("._")}
    actual = {k: v for k, v in manifest["adaptation_sha256"].items()
              if not k.startswith("._") and k in expected}
    expected.pop("gdn_verify.py")
    actual.pop("gdn_verify.py")
    assert actual == expected, (mode, "Other adaptation sources changed")
    if mode != FP:
        verifier = HERE.parent / "pro6000_vllm_lq" / "gdn_verify.py"
        assert binding["verifier_sha256"] == digest(verifier)
        assert binding["verifier_sha256"] == manifest["adaptation_sha256"]["gdn_verify.py"]
        if mode == SHARED:
            kernel = verifier.with_name("gdn_shared_verify.py")
            assert binding["shared_kernel_sha256"] == digest(kernel)
            assert binding["shared_kernel_sha256"] == manifest["adaptation_sha256"][kernel.name]
    exit_info = read(path / "exit.json")
    assert exit_info["shared_verify_env"] == str(int(mode == SHARED))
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


def repository_reference(path):
    assert read(path / "exit.json")["returncode"] == 0
    manifest = read(path / "manifest.json")
    assert (manifest["precision"], manifest["strategy"], manifest["batch"], manifest["repeat"]) == ("fp", "B", BATCH, 1)
    assert read(path / "timing.json")["active_rows"] == [[BATCH, BATCH * 4, STEPS]]
    return manifest


def execute(root, mode, repeat, reference):
    if (valid := latest(root, mode, repeat, reference)) is not None:
        print("RESUME", valid[0], flush=True)
        return
    path = directory(root, mode, repeat) / str(time.time_ns())
    path.parent.mkdir(parents=True, exist_ok=True)
    setting = str(int(mode == SHARED))
    env = dict(os.environ, PRO6000_GDN_SHARED_VERIFY=setting)
    argv = [sys.executable, "-B", "-u", str(HERE / "case.py"), "--mode", mode,
            "--out", str(path), "--batch", str(BATCH), "--repeat", str(repeat)]
    print("START", mode, repeat, path, flush=True)
    with path.with_suffix(".log").open("x") as log:
        process = subprocess.run(argv, env=env, stdout=log, stderr=subprocess.STDOUT, check=False)
    path.mkdir(exist_ok=True)
    save(path / "exit.json", dict(returncode=process.returncode, argv=argv, shared_verify_env=setting))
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
            rows.append(row)
            found[mode, repeat], timings[mode, repeat] = row, timing
    pairings = []
    for repeat in REPEATS:
        if not all((mode, repeat) in found for mode in MODES):
            continue
        fp, old, shared = (found[mode, repeat] for mode in MODES)
        old_path, shared_path = (timings[mode, repeat] for mode in (OLD, SHARED))
        exact = old_path["outputs"] == shared_path["outputs"] and old_path["per_round"] == shared_path["per_round"]
        pairings.append(dict(repeat=repeat, old_over_fp=old["tok_s"] / fp["tok_s"],
                             shared_over_old=shared["tok_s"] / old["tok_s"],
                             shared_over_fp=shared["tok_s"] / fp["tok_s"],
                             saved_ms_per_round=old["ms_per_round"] - shared["ms_per_round"],
                             shared_minus_fp_ms_per_round=shared["ms_per_round"] - fp["ms_per_round"],
                             exact_lq_output_hashes_lengths_and_round_counts=exact))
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
        for name in ("old_over_fp", "shared_over_old", "shared_over_fp", "saved_ms_per_round"):
            values = [row[name] for row in pairings]
            summary[f"{name}_median"] = median(values)
            summary[f"{name}_range"] = [min(values), max(values)]
        summary["lq_formal_output_match"] = all(p["exact_lq_output_hashes_lengths_and_round_counts"] for p in pairings)
    if len(pairings) == len(REPEATS):
        summary["reaches_savings_target"] = summary["saved_ms_per_round_median"] >= SAVINGS_TARGET_MS
        summary["reaches_fp_throughput"] = summary["shared_over_fp_median"] >= 1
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
    cli.add_argument("--reference", required=True, type=Path, help="Original FP32-B repeat-1 receipt directory")
    cli.add_argument("--admission", required=True, type=Path, help="Passed independent correctness receipt")
    cli.add_argument("--report-only", action="store_true")
    args = cli.parse_args()
    admission = read(args.admission)
    assert admission["qualified"] is True, args.admission
    verifier = HERE.parent / "pro6000_vllm_lq" / "gdn_verify.py"
    assert admission["verifier_sha256"] == digest(verifier), "Correctness receipt belongs to another verifier"
    assert admission["shared_kernel_sha256"] == digest(verifier.with_name("gdn_shared_verify.py"))
    reference = repository_reference(args.reference)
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
