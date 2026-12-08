"""Verify and pair the FA2 and grouped target backends on the exact 32K batch."""

import argparse
from pathlib import Path
import subprocess
import sys
import time

from split_case import HERE, long_case, source_hashes
import paired_long
import paired_refresh
import paired_stage0
import validate_stage0


VARIANTS = {"fa2_b": ("fa2", "full_b"), "split_b": ("split", "full_b"),
            "fa2_f": ("fa2", "shared_refresh_f"), "split_f": ("split", "shared_refresh_f")}
ORDERS = (
    ("fa2_b", "split_b", "fa2_f", "split_f"),
    ("split_f", "fa2_f", "split_b", "fa2_b"),
    ("split_b", "fa2_b", "split_f", "fa2_f"),
)
COMPARISONS = (("split_b", "fa2_b"), ("split_f", "fa2_f"),
               ("split_f", "split_b"), ("fa2_f", "fa2_b"))
TARGET_LAYERS = list(range(3, 32, 4))
LENGTH = long_case.LENGTH
STEPS = paired_stage0.STEPS


def plan(root, variant, repeat):
    backend, draft = VARIANTS[variant]
    directory = root if repeat == 0 and backend == "fa2" else root / backend
    return backend, draft, directory


def validate_target_receipt(path, batch):
    snapshots = paired_stage0.read(path / "target_verifier.json")
    first, last = (snapshots[key] for key in ("before", "after"))
    for sample in (first, last):
        assert sample["splits"] == 16 and sample["verification_width"] == 4
        assert sample["batch"] == batch and sample["layer_ids"] == TARGET_LAYERS
        assert len(sample["layers"]) == len(TARGET_LAYERS)
    assert first["layers"].keys() == last["layers"].keys()
    for layer, now in last["layers"].items():
        prior = first["layers"][layer]
        assert now["rounds"] - prior["rounds"] == STEPS
        assert now["full_batch_rounds"] - prior["full_batch_rounds"] == STEPS
        lengths = now["last_sequence_lengths"]
        assert len(lengths) == batch and min(lengths) >= LENGTH
        assert now["last_query_widths"] == [4] * batch
        assert now["first_request_prefixes"] == list(range(lengths[0] - 3, lengths[0] + 1))
        assert now["capture_shapes"]
    return snapshots


def latest(root, variant, batch, repeat):
    backend, draft, directory = plan(root, variant, repeat)
    receipt = paired_long.latest(directory, draft, batch, repeat)
    if receipt is None:
        return None
    path, manifest, timing = receipt
    if not (backend == "fa2" and repeat == 0):
        binding = manifest["target_verifier_benchmark"]
        if binding["source_sha256"] != source_hashes():
            return None
        assert binding["backend"] == backend and binding["full_target_history"] and binding["depth"] == 4
    if backend == "split":
        validate_target_receipt(path, batch)
    return path, manifest, timing


def execute(root, variant, batch, repeat):
    if (ready := latest(root, variant, batch, repeat)) is not None:
        print("REUSE", ready[0], flush=True)
        return ready
    backend, draft, directory = plan(root, variant, repeat)
    path = paired_stage0.point(directory, draft, batch, repeat) / str(time.time_ns())
    path.parent.mkdir(parents=True, exist_ok=True)
    argv = [sys.executable, "-B", "-u", str(HERE / "split_case.py"), "--variant", draft,
            "--backend", backend, "--out", str(path), "--batch", str(batch), "--repeat", str(repeat)]
    if repeat == 0:
        argv.append("--check")
    print("START", variant, path, flush=True)
    with path.with_suffix(".log").open("x") as log:
        result = subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT, check=False)
    paired_stage0.save(path / "exit.json", dict(returncode=result.returncode, argv=argv))
    result.check_returncode()
    receipt = latest(root, variant, batch, repeat)
    if receipt is None or receipt[0] != path:
        raise RuntimeError(f"Invalid {variant} receipt at {path}")
    print("DONE", variant, path, receipt[2]["tok_s"], flush=True)
    return receipt


def qualify(root):
    evidence = root / "qualification"
    rollback = evidence / "gdn-rollback.json"
    assert rollback.with_suffix(".exit").read_text().strip() == "0"
    fixture = paired_stage0.read(rollback)
    assert fixture["graph_replay"] and fixture["trials"]
    assert all(trial["all_candidate_and_resumed_state_bits_exact"] for trial in fixture["trials"])
    kernel = evidence / "target-kernel.json"
    fixture = paired_stage0.read(kernel)
    assert fixture["qualified"] and fixture["source_sha256"] == source_hashes()["grouped_target.py"]
    report = {}
    for mode in ("b", "f"):
        a, b = (execute(root, f"{backend}_{mode}", 2, 0) for backend in ("fa2", "split"))
        assert paired_stage0.same_inputs(a[1], b[1])
        assert a[1]["adaptation_sha256"] == b[1]["adaptation_sha256"]
        assert a[1]["followup"]["files"] == b[1]["followup"]["files"]
        traces = [paired_stage0.read(path / "model_replay.json") for path, _, _ in (a, b)]
        flat = [validate_stage0.actual_trace(m, t, trace) for (_, m, t), trace in zip((a, b), traces)]
        divergence = {}
        for request, ids in flat[0].items():
            candidate = flat[1][request]
            common = min(len(ids), len(candidate))
            first = validate_stage0.first_difference(ids[:common], candidate[:common])
            divergence[request] = dict(fa2_tokens=len(ids), split_tokens=len(candidate),
                                      first_differing_token=first,
                                      fa2_token=ids[first] if first is not None else None,
                                      split_token=candidate[first] if first is not None else None)
        report[mode.upper()] = dict(
            exact_target_tokens=flat[0] == flat[1],
            exact_acceptance_per_round=traces[0]["accepted_per_round"] == traces[1]["accepted_per_round"],
            exact_trace=traces[0] == traces[1], tokens=divergence,
            first_differing_round={key: validate_stage0.first_difference(traces[0][key], traces[1][key])
                                   for key in traces[0]},
            transcripts={backend: validate_stage0.bind(leg[0], validate_stage0.CORE)
                         for backend, leg in zip(("fa2", "split"), (a, b))})
        paired_stage0.save(evidence / "model-32k.json",
             dict(arms=report, rollback_sha256=paired_stage0.digest(rollback),
                  kernel_sha256=paired_stage0.digest(kernel)))
    exact = all(arm["exact_trace"] for arm in report.values())
    if not exact:
        raise RuntimeError("32K model qualification differs; see qualification/model-32k.json")
    print("QUALIFIED", "B and F exact target tokens and acceptance", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()

    def report():
        paired_stage0.report(args.root, variants=VARIANTS, retrieve=latest, comparisons=COMPARISONS)

    if args.report_only:
        report()
        return
    qualify(args.root)
    for repeat, order in enumerate(ORDERS, start=1):
        for variant in order:
            execute(args.root, variant, 32, repeat)
            report()


if __name__ == "__main__":
    main()
