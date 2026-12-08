"""Check and time the one-scan refresh added to GDN's shared-stage F."""

import argparse
from pathlib import Path
import subprocess
import sys

import paired_stage0 as original
from paired_stage0 import HERE, REPEATS, digest, read, save
from refresh_case import source_hashes
from validate_stage0 import compare


VARIANT = "shared_refresh_f"
VARIANTS = ("full_b", "shared_f", VARIANT)
COMPARISONS = ((VARIANT, "shared_f"), (VARIANT, "full_b"), ("shared_f", "full_b"))


def no_timed_compilation(path):
    log = path.with_suffix(".log").read_text()
    _, start, after_start = log.partition("\nCLOCK_START\n")
    if not start:
        return False
    for line in after_start.splitlines():
        if line.startswith("DONE "):
            return True
        if any(marker in line for marker in ("JIT compilation", "autotuning benchmark", "Autotuning kernel")):
            return False
    return False


def latest(root, variant, batch, repeat):
    if variant != VARIANT:
        return original.latest(root, variant, batch, repeat)
    for path in sorted(original.point(root, variant, batch, repeat).glob("*/"), reverse=True):
        result = original.checked_case(path, "shared_f", batch, repeat, refresh_path="one_scan")
        if result is None:
            continue
        _, manifest, timing = result
        binding = manifest["refresh_benchmark"]
        if binding["source_sha256"] != source_hashes():
            continue
        if not no_timed_compilation(path):
            continue
        assert binding["variant"] == variant and binding["prefill"] == "legacy_draft_query_64"
        route = read(path / "refresh_kernel.json")
        assert route["implementation"] == "refresh_one_scan.rank_remote"
        assert route["source_sha256"] == binding["source_sha256"]["refresh_one_scan.py"]
        before, after = (timing[f"selection_{edge}"] for edge in ("before", "after"))
        assert route["calls"]["prefill"] == after["initial"] == batch
        assert route["calls"]["warmup_alignments"] > 0
        assert route["calls"]["target_refresh"] == after["refreshes"]
        assert route["calls"]["shadow_exact"] == (after["refreshes"] if repeat == 0 else 0)
        assert route["timed_refreshes"] == after["refreshes"] - before["refreshes"] > 0
        assert route["target_layer"] == after["target_layer"]
        assert route["target_last_refresh"] == after["last_refresh"]
        return result
    return None


def execute(root, variant, batch, repeat):
    worker = "refresh_case.py" if variant == VARIANT else "stage0_case.py"
    return original.execute(root, variant, batch, repeat, retrieve=latest, worker=worker)


def qualify(root, prior):
    prior_checks = prior / "qualification"
    admission = read(prior_checks / "admission.json")
    assert admission["qualified"] and admission["sources"] == original.source_hashes()
    assert all(digest(prior_checks / name) == expected for name, expected in admission["files"].items())
    assert read(prior / "summary.json")["completed"] == 9
    assert (prior / "logs" / "formal.exit").read_text().strip() == "0"

    kernel_sha = source_hashes()["refresh_one_scan.py"]
    kernel_path = root / "qualification" / f"refresh-one-scan-{kernel_sha[:12]}.json"
    if not kernel_path.exists():
        subprocess.run([sys.executable, "-B", "-u", str(HERE / "qualify_refresh_one_scan.py"),
                        "--out", str(kernel_path), "--timing-repeats", "3"], check=True)
    kernel = read(kernel_path)
    assert kernel["qualified"] and kernel["uuid"].removeprefix("GPU-") == original.GPU_UUID
    assert kernel["source_sha256"] == kernel_sha

    fast, shared = (original.latest(prior, variant, 2, 0)[0] for variant in ("fast_f", "shared_f"))
    candidate = execute(root, VARIANT, 2, 0)[0]
    model = compare(fast, candidate)
    model["shared_control"] = dict(path=str(shared), trace_sha256=digest(shared / "model_replay.json"))
    model["exact_shared_control_trace"] = read(shared / "model_replay.json") == read(candidate / "model_replay.json")
    model["refresh_kernel"] = read(candidate / "refresh_kernel.json")
    model["refresh_qualification"] = kernel_path.name
    model["refresh_qualification_sha256"] = digest(kernel_path)
    model["previous_qualification_sha256"] = digest(prior_checks / "admission.json")
    save(root / "qualification" / "model-with-refresh.json", model)
    assert model["qualified"] and model["exact_shared_control_trace"]
    print("QUALIFIED REFRESH", candidate, flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("prior", type=Path)
    cli.add_argument("--report-only", action="store_true")
    args = cli.parse_args()
    if not args.report_only:
        qualify(args.root, args.prior)
        for repeat in REPEATS:
            start = repeat - 1
            for variant in (*VARIANTS[start:], *VARIANTS[:start]):
                execute(args.root, variant, 32, repeat)
                original.report(args.root, variants=VARIANTS, retrieve=latest, comparisons=COMPARISONS)
    else:
        original.report(args.root, variants=VARIANTS, retrieve=latest, comparisons=COMPARISONS)


if __name__ == "__main__":
    main()
