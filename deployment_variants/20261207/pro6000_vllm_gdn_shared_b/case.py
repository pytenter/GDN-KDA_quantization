"""Run one complete-draft case through the original PRO 6000 timing entry."""

import argparse
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
SIX = HERE.parent / "pro6000_vllm_gdn_six"
sys.path.insert(1, str(SIX))
import six_case


MODES = {"fp32-b": "fp", "leapquant-b": "lq", "shared-leapquant-b": "lq"}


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
    shared = args.mode == "shared-leapquant-b"
    assert os.environ.get("PRO6000_GDN_SHARED_VERIFY") == str(int(shared))
    six_case.run(args)

    manifest_path = args.out / "manifest.json"
    manifest = six_case.long_case.stage0_case.run_case.read(manifest_path)
    binding = dict(mode=args.mode, shared_enabled=shared, case_sha256=six_case.digest(Path(__file__)))
    if args.precision == "lq":
        verifier = sys.modules["gdn_verify"]
        deployed = HERE.parent / "pro6000_vllm_lq" / "gdn_verify.py"
        actual = Path(verifier.__file__).resolve()
        assert actual == deployed.resolve(), (actual, deployed)
        binding.update(verifier_sha256=six_case.digest(actual), verifier_path=str(actual))
        assert verifier._SHARED_VERIFY == shared
        assert binding["verifier_sha256"] == manifest["adaptation_sha256"]["gdn_verify.py"]
        if shared:
            shared_kernel = Path(sys.modules["gdn_shared_verify"].__file__).resolve()
            assert shared_kernel == deployed.with_name("gdn_shared_verify.py").resolve()
            binding["shared_kernel_sha256"] = six_case.digest(shared_kernel)
            assert binding["shared_kernel_sha256"] == manifest["adaptation_sha256"]["gdn_shared_verify.py"]
    manifest["shared_b"] = binding
    six_case.measure.save(manifest_path, manifest)


if __name__ == "__main__":
    main()
