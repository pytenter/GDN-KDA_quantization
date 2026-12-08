"""Run a complete-draft case with the frozen PRO 6000 B benchmark."""

import argparse
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
LQ = HERE.parent / "pro6000_vllm_lq"
sys.path.insert(1, str(HERE.parent / "pro6000_vllm_gdn_six"))
import six_case

FP, SHARED, FUSED = "fp32-b", "shared-leapquant-b", "fused-leapquant-b"
MODES = {FP: "fp", SHARED: "lq", FUSED: "lq"}
ADAPTERS = ("gdn_verify", "gdn_shared_verify", "gdn_fused_verify")


def environment(mode):
    return dict(PRO6000_GDN_SHARED_VERIFY=str(int(mode != FP)),
                PRO6000_GDN_FUSED_VERIFY=str(int(mode == FUSED)))


def adapter_hash(name):
    actual = Path(sys.modules[name].__file__).resolve()
    expected = (LQ / f"{name}.py").resolve()
    if actual != expected:
        raise RuntimeError(f"{name} loaded from {actual}, expected {expected}")
    return six_case.digest(actual)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=MODES)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--base", type=Path, default=Path(six_case.measure.DEFAULT_BASE))
    parser.add_argument("--batch", type=int, choices=(2, 32), default=32)
    parser.add_argument("--repeat", required=True, type=int, choices=(0, 1, 2, 3))
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    assert (args.batch, args.repeat) == (2, 0) if args.check else args.batch == 32 and args.repeat > 0
    args.precision, args.strategy = MODES[args.mode], "B"
    settings = environment(args.mode)
    assert all(os.environ.get(key) == value for key, value in settings.items())
    six_case.run(args)

    manifest_path = args.out / "manifest.json"
    manifest = six_case.long_case.stage0_case.run_case.read(manifest_path)
    source_names = () if args.mode == FP else ADAPTERS[:3 if args.mode == FUSED else 2]
    adapters = {f"{name}.py": adapter_hash(name) for name in source_names}
    assert all(manifest["adaptation_sha256"][name] == value for name, value in adapters.items())
    if args.mode != FP:
        assert sys.modules["gdn_verify"]._SHARED_VERIFY
    manifest["fused_b"] = dict(mode=args.mode, environment=settings, adapter_sha256=adapters,
                               case_sha256=six_case.digest(Path(__file__)))
    six_case.measure.save(manifest_path, manifest)


if __name__ == "__main__":
    main()
