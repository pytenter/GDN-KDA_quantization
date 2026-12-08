"""Qualify and time the 32K continuation of the same GDN experiment."""

import argparse
from pathlib import Path
import subprocess
import sys
import time

from long_case import HERE, LENGTH, VARIANTS, load_inputs, source_hash
import paired_refresh
import paired_stage0
import validate_stage0

paired_stage0.LENGTH = LENGTH

BATCH = 32


def latest(root, variant, batch, repeat):
    receipt = paired_refresh.latest(root, variant, batch, repeat)
    if receipt is None:
        return None
    path, manifest, timing = receipt
    if not paired_refresh.no_timed_compilation(path):
        return None
    assert manifest["length_benchmark"] == dict(exact_prefix_tokens=LENGTH, variant=variant,
                                                   source_sha256=source_hash())
    base = Path(manifest["config"]["model"]).parent.parent
    _, inputs, source = load_inputs(base, "gdn", LENGTH, batch)
    assert list(manifest["inputs"].items()) == list(inputs.items())
    assert manifest["frozen_book_sha256"] == source
    assert min(timing["draft_history_start"]) >= LENGTH
    return path, manifest, timing


def execute(root, variant, batch, repeat):
    if (ready := latest(root, variant, batch, repeat)) is not None:
        print("REUSE", ready[0], flush=True)
        return ready
    path = paired_stage0.point(root, variant, batch, repeat) / str(time.time_ns())
    path.parent.mkdir(parents=True, exist_ok=True)
    argv = [sys.executable, "-B", "-u", str(HERE / "long_case.py"), "--variant", variant,
            "--out", str(path), "--batch", str(batch), "--repeat", str(repeat)]
    if repeat == 0:
        argv.append("--check")
    print("START", path, flush=True)
    with path.with_suffix(".log").open("x") as log:
        result = subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT, check=False)
    paired_stage0.save(path / "exit.json", dict(returncode=result.returncode, argv=argv))
    result.check_returncode()
    receipt = latest(root, variant, batch, repeat)
    if receipt is None or receipt[0] != path:
        raise RuntimeError(f"Invalid timing receipt at {path}; check the worker log")
    print("DONE", path, receipt[2]["tok_s"], flush=True)
    return receipt


def qualify(root):
    legs = [execute(root, variant, 2, 0) for variant in VARIANTS[1:]]
    traces, tokens, routes = [], [], []
    for path, manifest, timing in legs:
        trace = paired_stage0.read(path / "model_replay.json")
        tokens.append(validate_stage0.actual_trace(manifest, timing, trace))
        traces.append(trace)
        routes.append(validate_stage0.actual_path(timing))
    assert paired_stage0.same_inputs(legs[0][1], legs[1][1])
    proof = paired_stage0.read(legs[1][0] / "refresh_kernel.json")
    exact_trace = traces[0] == traces[1]
    exact_tokens = tokens[0] == tokens[1]
    exact_selection = routes[0]["last_refresh"] == routes[1]["last_refresh"]
    qualified = exact_trace and exact_tokens and exact_selection
    paired_stage0.save(root / "qualification/model-32k.json",
        dict(qualified=qualified, context=LENGTH, exact_commits_and_acceptance=exact_trace,
             exact_tokens=exact_tokens, exact_last_selection=exact_selection,
             tokens_by_request={key: len(value) for key, value in tokens[1].items()},
             paths={variant: validate_stage0.bind(leg[0], validate_stage0.CORE)
                    for variant, leg in zip(VARIANTS[1:], legs)},
             routes=routes, refresh=proof))
    assert qualified, "The two 32K F paths differ on the live checked requests"
    print("QUALIFIED", proof["calls"], flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--report-only", action="store_true")
    args = cli.parse_args()
    def report():
        paired_stage0.report(args.root, variants=VARIANTS, retrieve=latest,
                             comparisons=paired_refresh.COMPARISONS)
    if args.report_only:
        report()
        return
    qualify(args.root)
    for repeat in paired_stage0.REPEATS:
        start = repeat - 1
        for variant in (*VARIANTS[start:], *VARIANTS[:start]):
            execute(args.root, variant, BATCH, repeat)
            report()


if __name__ == "__main__":
    main()
