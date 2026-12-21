"""Check the archived Ling R8 P4 evidence without GPU access or private files."""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUN = "kda_r8_p41_p42_20261221_0949"
CODE = HERE / RUN
DATA = ROOT / "results" / RUN
# Existing blobs used verbatim by the original training and replay scripts.
ALIASES = {
    "r4.csv": ("kda_fastmtp_20261220_1633/offline_branches.csv",
               "17c258a39e4ab7806caed1b8ff927473d64ac1894a979a27183a78ef4b57a58c"),
    "historical.csv": ("kda_fastmtp_ablation_20261220_1848/native_scores.csv",
                       "8a409922ef7c63f8b5ecf52b22d3a18d6b1cd4dae052850df3cf1ce42be239a3"),
    "old_cost.csv": ("kda_mtp_p3_adaptive_pilot_20261219_1424/costs.csv",
                     "1b362823eda725b0274217b2002a35aed4555dedb909a9d10ba41fb60cfb0ee1"),
}


def check(root, name, digest):
    p = root / name
    if p.is_symlink() or not p.resolve().is_relative_to(root) or not p.is_file():
        raise ValueError(name)
    if hashlib.sha256(p.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Invalid digest for {name}")
    return p


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Optionally stage a new copy outside the repository")
    args = parser.parse_args()
    checks = (DATA / "CHECKSUMS.sha256").read_text().splitlines()
    assert len(checks) == 39
    files = {}
    for line in checks:
        digest, name = line.split("  ")
        assert Path(name).name == name and name not in files
        files[name] = check(DATA, name, digest)
    manifest = json.loads(files["manifest.json"].read_bytes())
    receipt = json.loads(files["verification.json"].read_bytes())
    reference = json.loads((CODE / "reference.json").read_bytes())
    assert receipt["ok"] and receipt["source_run"] == RUN == manifest["run"]
    assert manifest["reference"] == reference["base"] == manifest["source_commit"]
    assert manifest["history"] == reference["files"]
    for path, digest in manifest["history"].items():
        check(ROOT, path, digest)
    check(DATA, "jobs.csv", manifest["jobs_sha"])
    sources = {"README.md": files["README.md"], "reference.json": CODE / "reference.json",
               "gdn_history.csv": files["gdn_history.csv"]}
    for name, digest in manifest["code"].items():
        assert Path(name).name == name and name.endswith((".py", ".sh"))
        sources[name] = check(CODE, name, digest)
    for name, (path, digest) in ALIASES.items():
        sources[name] = check(ROOT / "results", path, digest)
    print(f'Verified {len(files)} results and {len(manifest["code"])} sources', flush=True)
    python = [sys.executable, "-B"]
    raw = subprocess.check_output([*python, CODE / "recompute4.py", DATA])
    counts = json.loads(raw)
    assert all(receipt[k] == v for k, v in counts.items())
    print(counts, flush=True)
    subprocess.run([*python, CODE / "stats4.py", DATA], check=True)
    if args.out:
        dest = args.out.resolve()
        if dest.is_relative_to(ROOT):
            parser.error("--out must be outside the repository")
        dest.mkdir(mode=0o700, parents=True, exist_ok=False)
        for name, path in sources.items():
            shutil.copyfile(path, dest / name)
        print(f"Staged {len(sources)} files. No GPU jobs started.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to keep verification enabled")
    main()
