"""Qualify fused verification against the ordered author-kernel oracle."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parent.parent
LQ = ROOT / "pro6000_vllm_lq"


def write(path, value):
    with path.open("x") as file:
        json.dump(value, file, indent=2, allow_nan=False)
        file.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    os.environ["PRO6000_GDN_SHARED_VERIFY"] = "1"
    os.environ["PRO6000_GDN_FUSED_VERIFY"] = "1"
    sys.path.insert(0, str(LQ))
    import torch
    import qualify_gdn_shared as base

    difference = {}
    exact = base.exact

    def check(actual, expected, label):
        try:
            exact(actual, expected, label)
        except AssertionError:
            delta = (actual.float() - expected.float()).abs()
            finite = torch.isfinite(delta)
            mismatch = actual != expected
            different = int(mismatch.sum().item())
            difference.update(label=label, dtype=str(actual.dtype), shape=list(actual.shape),
                              different=different, total=actual.numel(),
                              nonfinite=int((~finite).sum().item()),
                              max_abs=float(delta[finite].max().item()) if bool(finite.any()) else None,
                              first_difference=mismatch.nonzero()[0].tolist() if different else None)
            raise

    base.exact = check
    try:
        # Reuse the same synthetic sequence and all cross-boundary/rollback
        # cases. Its baseline has SHARED disabled and calls the author kernel.
        # Its optimized side uses the fused in-window implementation.
        with TemporaryDirectory(dir=args.out.parent) as tmp:
            original = Path(tmp) / "author-oracle.json"
            sys.argv = [str(base.__file__), "--out", str(original)]
            base.main()
            report = json.loads(original.read_bytes())
    except AssertionError as error:
        write(args.out, dict(passed=False, error=str(error), first_difference=difference))
        raise
    finally:
        base.exact = exact

    fused = Path(sys.modules["gdn_fused_verify"].__file__).resolve()
    assert fused == LQ / "gdn_fused_verify.py", fused
    report["source_sha256"][fused.name] = sha256(fused.read_bytes()).hexdigest()
    report["source_sha256"][Path(__file__).name] = sha256(Path(__file__).read_bytes()).hexdigest()
    events = [event for trial in report["trials"] for round_ in trial["rounds"]
              for event in round_["path_trace"].get("shared", [])
              if event["phase"] == "shared_checkpoint" and event.get("implementation") == "fused"]
    routed = {key: sum(event[key] for event in events) for key in ("shared_rows", "legacy_rows")}
    assert all(routed.values()), routed
    report.update(passed=True, comparison="ordered author steps against in-window fused verification",
                  fused_route_evidence=routed)
    write(args.out, report)


if __name__ == "__main__":
    main()
