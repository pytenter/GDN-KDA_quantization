"""Restore the published MTP sources in an empty directory. Never launch jobs."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def assemble(dest):
    dest = dest.expanduser().resolve()
    entries = json.loads((HERE / "sources.json").read_text())
    files = {}
    for entry in entries:
        src = (ROOT / entry["path"]).resolve()
        target = (dest / entry["runtime"]).resolve()
        if ROOT not in src.parents or dest not in target.parents or target in files:
            raise ValueError(entry["runtime"])
        if hashlib.sha256(src.read_bytes()).hexdigest() != entry["public_sha256"]:
            raise ValueError(f"Published file changed: {entry['path']}")
        files[target] = src
    dest.mkdir(parents=True, exist_ok=True)
    if any(dest.iterdir()):
        raise FileExistsError(f"Select an empty output directory: {dest}")
    for target, src in files.items():
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(src, target)
    for name in ("ops", "logs", "results", "fit", "cache"):
        (dest / name).mkdir()
    # postprocess.sh uses next/ and source/ on its module search path.
    shutil.copy(dest / "offline/v1_ablation.py", dest / "next/v1_ablation.py")
    keys = ROOT / "results/gdn_mtp_cost_aware_extended/analysis/prefix-keys.json"
    shutil.copy(keys, dest / "strict-dev.json")
    print(f"Verified and assembled {len(files)} sources in {dest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    assemble(parser.parse_args().output)
