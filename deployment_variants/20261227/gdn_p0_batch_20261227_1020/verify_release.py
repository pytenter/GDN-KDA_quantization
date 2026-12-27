"""Audit the two P0-D archives, paired development snapshot, and P0-A/B."""
from pathlib import Path
from collections import Counter
import csv
import hashlib
import json
import os
import subprocess
import sys
import tempfile

C = Path(__file__).resolve().parent
ROOT = C.parents[2]
D = ROOT / "results" / C.name
OLD = C.parent.parent / "20261226" / "gdn_p0c_hibana_20261226_1132" / "code"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def verify(listing, base, overrides=None, skip=()):
    seen = set()
    for line in listing.read_text().splitlines():
        digest, name = line.split("  ", 1)
        assert not Path(name).is_absolute() and ".." not in Path(name).parts and name not in seen
        seen.add(name)
        if name not in skip:
            p = (overrides or {}).get(name, base / name)
            assert sha(p) == digest, p
    assert seen and set(skip) <= seen


def run(cwd, script, *args):
    subprocess.run([sys.executable, "-B", str(script), *args], cwd=cwd, check=True)


def main():
    if not __debug__ or sys.version_info[:2] != (3, 11):
        raise SystemExit("Use Python 3.11 without -O.")
    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"
    for folder in (C, D):
        verify(folder / "SHA256SUMS", folder)
    verify(C / "adapt/sha256_sh.txt", C)
    verify(C / "adapt/sha256_local.txt", C, {"src/logic_d.py": C / "adapt/logic_d_local.py"})
    ab = D / "sh/P0_sh_results"
    original = C / "ab/ORIGINAL.sha256"
    assert sha(original) == json.loads((ab / "run.json").read_bytes())["package"]
    verify(original, OLD, {k: C / "ab" / k for k in ("audit.py", "overlay.py")},
           skip=("GDN_P0_Codex.md", "README.md"))
    verify(ab / "CHECKSUMS.sha256", ab)
    with (ab / "requests.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert len({x["job_id"] for x in rows}) == len(rows) == 4048
    assert Counter(x["stage"] for x in rows) == dict(dev=1984, test=1408, qual=408, diag=248)
    local = D / "local/P0_D_4B_final"
    for folder in (D / "sh/P0_D_9B_D1", local):
        verify(folder / "SHA256SUMS", folder)
        assert sha(folder / "protocol.json") == json.loads((folder / "lineage.json").read_bytes())["profile"]
        run(folder, C / "verify_counts.py")
        run(folder, "recompute_d.py")
        run(folder, "render_d.py")
    snapshot = D / "sh/P0_D_9B_development"
    verify(snapshot / "SHA256SUMS", snapshot)
    run(C, "recompute_dev.py")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        run(C, "analyze_mechanism.py", local, tmp)
        for f in ("4B_paired_cost.csv", "4B_mechanism.csv"):
            assert sha(tmp / f) == sha(D / "local" / f)
        run(C, "tables.py", tmp / "TABLES.md")
        assert sha(tmp / "TABLES.md") == sha(D / "TABLES.md")
    run(ab, "recompute.py")
    print("PASS: P0-A/B, P0-D 4B final, 9B D1 and partial development only.")


if __name__ == "__main__":
    main()
