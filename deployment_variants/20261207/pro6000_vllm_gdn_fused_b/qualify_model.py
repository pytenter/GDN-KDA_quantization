"""Compare the current shared and fused verifier on the same real B requests."""

import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parent.parent
SHARED = "PRO6000_GDN_SHARED_VERIFY"
FUSED = "PRO6000_GDN_FUSED_VERIFY"
CORE_MODULES = ("gdn_verify", "gdn_shared_verify", "gdn_fused_verify")


def previous_qualifier():
    path = ROOT / "pro6000_vllm_gdn_shared_b" / "qualify_model.py"
    spec = importlib.util.spec_from_file_location("shared_b_qualification", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def loaded_sources(digest, implementation):
    names = CORE_MODULES if implementation == "fused" else CORE_MODULES[:-1]
    sources = {}
    for name in names:
        actual = Path(sys.modules[name].__file__).resolve()
        assert actual == ROOT / "pro6000_vllm_lq" / f"{name}.py", actual
        sources[actual.name] = digest(actual)
    return sources


def run(args, base):
    os.environ[SHARED] = "1"
    os.environ[FUSED] = "1" if args.implementation == "fused" else "0"
    parameters = SimpleNamespace(implementation="shared", base=args.base, out=args.out)
    arrays = []
    if args.capture_numeric:
        os.environ.update(VLLM_USE_V2_MODEL_RUNNER="0", VLLM_ENABLE_V1_MULTIPROCESSING="0",
                          VLLM_PLUGINS="", VLLM_WORKER_MULTIPROC_METHOD="spawn",
                          FLASHINFER_CUDA_ARCH_LIST="12.0a", VLLM_USE_FLASHINFER_SAMPLER="0",
                          HF_HUB_OFFLINE="1", VLLM_GDN_DECODE_KERNEL="triton")
        import numpy as np
        from vllm.v1.worker.gpu_model_runner import GPUModelRunner

        sample = GPUModelRunner._sample

        def record(runner, logits, spec_decode_metadata):
            if spec_decode_metadata is not None:
                arrays.append(logits.detach().float().cpu().numpy())
            return sample(runner, logits, spec_decode_metadata)

        GPUModelRunner._sample = record
        try:
            base.run_case(parameters)
        finally:
            GPUModelRunner._sample = sample
        assert len(arrays) >= base.STEPS
        np.save(args.out / "diagnostic-logits.npy", np.stack(arrays[-base.STEPS:]))
    else:
        base.run_case(parameters)
    paths = loaded_sources(base.digest, args.implementation)
    raw = args.out / "raw_target_logits.json"
    diagnostic = args.out / "diagnostic-logits.npy"
    binding = dict(implementation=args.implementation, fused_flag=os.environ[FUSED],
                   shared_flag=os.environ[SHARED], sources=paths, raw_sha256=base.digest(raw),
                   diagnostic_sha256=base.digest(diagnostic) if args.capture_numeric else None)
    with (args.out / "implementation.json").open("x") as file:
        json.dump(binding, file, indent=2)


def load(base, path, implementation):
    report = base.load(path, "shared")
    binding = base.read(path / "implementation.json")
    assert binding["implementation"] == implementation
    assert binding["shared_flag"] == "1" and binding["fused_flag"] == ("1" if implementation == "fused" else "0")
    assert binding["raw_sha256"] == report["sha256"]["raw_target_logits.json"]
    names = CORE_MODULES if implementation == "fused" else CORE_MODULES[:-1]
    assert set(binding["sources"]) == {f"{name}.py" for name in names}
    assert binding["sources"]["gdn_verify.py"] == report["logits"]["verifier_sha256"]
    assert binding["sources"] == {name: report["manifest"]["adaptation_sha256"][name]
                                   for name in binding["sources"]}
    if implementation == "fused":
        assert binding["sources"] == {name: base.digest(ROOT / "pro6000_vllm_lq" / name)
                                       for name in binding["sources"]}
    if binding["diagnostic_sha256"] is not None:
        assert binding["diagnostic_sha256"] == base.digest(path / "diagnostic-logits.npy")
    report["binding"] = binding
    report["sha256"]["implementation.json"] = base.digest(path / "implementation.json")
    return report


def numerical_diagnostics(args, shared, fused):
    if not all(arm["binding"]["diagnostic_sha256"] for arm in (shared, fused)):
        return None
    import numpy as np

    before = np.load(args.shared / "diagnostic-logits.npy", mmap_mode="r")
    after = np.load(args.fused / "diagnostic-logits.npy", mmap_mode="r")
    if (before.shape != after.shape or any(a["request_order"] != b["request_order"]
            for a, b in zip(shared["logits"]["frames"], fused["logits"]["frames"]))):
        return dict(aligned=False, shared_shape=list(before.shape), fused_shape=list(after.shape))
    max_abs = 0.0
    changed = 0
    for left, right in zip(before, after):
        max_abs = max(max_abs, float(np.abs(left - right).max()))
        changed += int(np.count_nonzero(left != right))
    return dict(aligned=True, elements=int(before.size), different_elements=changed, max_abs_error=max_abs)


def compare(args, base):
    assert args.shared.resolve() != args.fused.resolve()
    shared = load(base, args.shared, "shared")
    fused = load(base, args.fused, "fused")
    for key in ("model", "strategy", "precision", "context", "batch", "width", "steps", "uuid",
                "gpu", "vllm", "tilelang", "torch", "cuda", "config", "inputs", "frozen_book_sha256",
                "author_source_sha256", "model_files", "draft_files", "target_verifier_benchmark"):
        assert shared["manifest"][key] == fused["manifest"][key], key
    errors = {}
    first_difference = next((i for i, (a, b) in enumerate(zip(shared["logits"]["frames"],
                                fused["logits"]["frames"])) if a != b), None)
    if first_difference is not None:
        errors["first_different_verify_frame"] = first_difference
    for name in ("warm_frames", "timed_frames", "accepted_per_round"):
        if shared["replay"][name] != fused["replay"][name]:
            errors[name] = "different"
    if shared["timing"]["outputs"] != fused["timing"]["outputs"]:
        errors["timed_output_ranges_or_hashes"] = "different"
    result = dict(
        passed=not errors, failed_checks=errors, requests=base.BATCH, verified_rounds=base.STEPS,
        context_tokens=32768, grouped_split_kv=16, cuda_graph=True,
        exact_raw_logits=first_difference is None,
        exact_accepted_lengths="accepted_per_round" not in errors,
        exact_committed_tokens="warm_frames" not in errors and "timed_frames" not in errors,
        numerical_diagnostics=numerical_diagnostics(args, shared, fused),
        shared=dict(counts=shared["counts"], receipt_sha256=shared["sha256"]),
        fused=dict(counts=fused["counts"], receipt_sha256=fused["sha256"]),
    )
    with args.out.open("x") as file:
        json.dump(result, file, indent=2, allow_nan=False)
        file.write("\n")
    print(json.dumps(result), flush=True)
    return int(bool(errors))


def main():
    base = previous_qualifier()
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_subparsers(dest="command", required=True)
    execute = command.add_parser("run")
    execute.add_argument("--implementation", choices=("shared", "fused"), required=True)
    execute.add_argument("--out", type=Path, required=True)
    execute.add_argument("--base", type=Path, default=base.BASE)
    execute.add_argument("--capture-numeric", action="store_true")
    check = command.add_parser("compare")
    check.add_argument("--shared", type=Path, required=True)
    check.add_argument("--fused", type=Path, required=True)
    check.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "run":
        return run(args, base)
    return compare(args, base)


if __name__ == "__main__":
    sys.exit(main())
