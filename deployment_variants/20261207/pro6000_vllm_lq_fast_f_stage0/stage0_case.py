"""Run one GDN 8K case using the frozen 4K/8K runner and one draft override."""

import argparse
from hashlib import sha256
from pathlib import Path
import sys
from types import SimpleNamespace


HERE = Path(__file__).resolve().parent
FAST = HERE.parent / "pro6000_vllm_lq_fast_f"
sys.path.insert(1, str(FAST))
import run_case


VARIANTS = ("full_b", "fast_f", "shared_f")
LENGTH = 8192
STEPS = run_case.measure.STEPS
FILES = ("stage0_case.py", "stage0_adapter.py", "grouped_stage0.py")


def source_hashes():
    return {name: sha256((HERE / name).read_bytes()).hexdigest() for name in FILES}


def run(args):
    captures = []
    if args.variant == "shared_f":
        import torch
        import stage0_adapter

        shared = stage0_adapter.shared_stage0
        old_dispatch = stage0_adapter.fast_rift.indexed_attention

        def observe(query, keys, values, logical, physical, positions, requests, scale,
                    *, compensate=False):
            if torch.cuda.is_current_stream_capturing():
                captures.append(dict(requests=logical.shape[0], packed=query.shape[0], heads=query.shape[1],
                                     kv_heads=keys.shape[2], width=logical.shape[-1]))
            return shared(query, keys, values, logical, physical, positions, requests, scale,
                          compensate=compensate)

        stage0_adapter.shared_stage0 = observe
        stage0_adapter.fast_rift.indexed_attention = stage0_adapter.dispatch
    try:
        run_case.run(SimpleNamespace(model="gdn", base=args.base, out=args.out, length=LENGTH,
                                     variant="fast_f" if args.variant == "shared_f" else args.variant,
                                     batch=args.batch, repeat=args.repeat, check=args.check))
    finally:
        if args.variant == "shared_f":
            stage0_adapter.shared_stage0 = shared
            stage0_adapter.fast_rift.indexed_attention = old_dispatch

    manifest_path = args.out / "manifest.json"
    manifest = run_case.read(manifest_path)
    manifest["stage0_benchmark"] = dict(variant=args.variant, source_sha256=source_hashes(),
                                        draft_history_budget=None if args.variant == "full_b" else 2048,
                                        target_full_history=True, target_w16=True, refresh_path="original")
    run_case.measure.save(manifest_path, manifest)
    if args.variant == "shared_f":
        assert captures == [dict(requests=args.batch, packed=args.batch * 4, heads=16, kv_heads=4, width=2052)]
        timing = run_case.read(args.out / "timing.json")
        clocks = {}
        for edge in ("before", "after"):
            stage = timing[f"selection_{edge}"]["draft_graph"]
            clocks[edge] = {name: stage[name][0] for name in ("indexed_forwards", "replays")}
        assert all(clocks["after"][name] - value == STEPS for name, value in clocks["before"].items())
        run_case.measure.save(args.out / "stage0_kernel.json", dict(
            implementation="grouped_stage0.indexed_attention", source_sha256=source_hashes()["grouped_stage0.py"],
            capture_calls=captures, counter_source="original stage-0 GPU counter recorded in the same graph",
            **clocks))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--variant", required=True, choices=VARIANTS)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--base", type=Path, default=Path(run_case.measure.DEFAULT_BASE))
    cli.add_argument("--batch", required=True, type=int, choices=(2, 32))
    cli.add_argument("--repeat", required=True, type=int, choices=(0, 1, 2, 3))
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    assert (args.batch, args.repeat) == (2, 0) if args.check else args.batch == 32 and args.repeat > 0
    run(args)


if __name__ == "__main__":
    main()
