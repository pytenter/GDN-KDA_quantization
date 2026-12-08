"""Run the established 32K case with a selectable target verifier."""

import argparse
from hashlib import sha256
import os
from pathlib import Path
import sys
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
LONG = HERE.parent / "pro6000_vllm_lq_gdn_32k"
sys.path.insert(1, str(LONG))

import long_case


BACKENDS = ("fa2", "split")


def source_hashes():
    return {name: sha256((HERE / name).read_bytes()).hexdigest()
            for name in ("split_case.py", "target_adapter.py", "grouped_target.py")}


def run(args):
    from long_case import stage0_case

    os.environ.update(VLLM_USE_V2_MODEL_RUNNER="0", VLLM_ENABLE_V1_MULTIPROCESSING="0",
                      VLLM_PLUGINS="", VLLM_WORKER_MULTIPROC_METHOD="spawn",
                      FLASHINFER_CUDA_ARCH_LIST="12.0a", VLLM_USE_FLASHINFER_SAMPLER="0",
                      HF_HUB_OFFLINE="1", VLLM_GDN_DECODE_KERNEL="triton")
    import torch

    sources = source_hashes()
    before = {}
    reset = torch.cuda.reset_peak_memory_stats
    if args.backend == "split":
        from target_adapter import install
        receipt = install(args.batch)

        def before_timing(*pos, **kwargs):
            if (sys._getframe(1).f_globals.get("__name__") == "run_case"
                    and sys._getframe(2).f_globals.get("__name__") == "measure"):
                before.update(receipt())
            return reset(*pos, **kwargs)

        torch.cuda.reset_peak_memory_stats = before_timing

    try:
        long_case.run(SimpleNamespace(variant=args.variant, batch=args.batch, repeat=args.repeat,
                                     check=args.check, base=args.base, out=args.out))
    finally:
        torch.cuda.reset_peak_memory_stats = reset

    assert sources == source_hashes()
    path = args.out / "manifest.json"
    manifest = stage0_case.run_case.read(path)
    manifest["target_verifier_benchmark"] = dict(backend=args.backend, source_sha256=sources,
                                                  full_target_history=True, depth=4,
                                                  split_count=16 if args.backend == "split" else None)
    save = stage0_case.run_case.measure.save
    save(path, manifest)
    if args.backend == "split":
        assert before, "No target-verifier snapshot was read at the timing boundary"
        save(args.out / "target_verifier.json", dict(before=before, after=receipt()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", required=True, choices=BACKENDS)
    parser.add_argument("--variant", required=True, choices=("full_b", "shared_refresh_f"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--base", type=Path, default=Path(long_case.stage0_case.run_case.measure.DEFAULT_BASE))
    parser.add_argument("--batch", required=True, type=int, choices=(2, 32))
    parser.add_argument("--repeat", required=True, type=int, choices=(0, 1, 2, 3))
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    assert (args.batch, args.repeat) == (2, 0) if args.check else args.batch == 32 and args.repeat > 0
    run(args)


if __name__ == "__main__":
    main()
