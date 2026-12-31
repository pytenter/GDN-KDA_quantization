"""Check a public fast release and replay the statistics without GPU or private inputs."""
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile
from collections import Counter

CODE = Path(__file__).resolve().parent
RESULT = CODE.parents[2] / "results" / CODE.name
ZIP = "DraftLatch_LocalTau_Fast_Results.zip"
ZIP_HASH = "3cf95301869b4b35ae2fea9012692bbe75b466a78d0de29bb2d9b45c1cd95c11"


def require(value, reason):
    if not value:
        raise ValueError(reason)


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def manifest(path):
    entries = {}
    for entry in path.read_text(encoding="utf-8").splitlines():
        hexdigest, name = entry.split(None, 1)
        require(name not in entries and not Path(name).is_absolute() and ".." not in Path(name).parts, name)
        entries[name] = hexdigest
    return entries


def check_manifest(path):
    entries = manifest(path)
    for name, value in entries.items():
        require(digest(path.parent / name) == value, name)
    return entries


def main():
    require(__debug__, "Enable Python assertions for the independent statistical checks")
    require(digest(RESULT / ZIP) == ZIP_HASH, "Original sanitized ZIP")
    check_manifest(RESULT / (ZIP + ".sha256"))
    files = check_manifest(RESULT / "SHA256SUMS")
    check_manifest(RESULT / "tables" / "SHA256SUMS")
    check_manifest(RESULT / "validation" / "mtfix" / "SHA256SUMS")
    for variant in ("shared4", "shared4ret"):
        check_manifest(RESULT / "validation" / (variant + ".sha256"))
    kit = manifest(CODE / "PRIVATE_KIT.sha256")
    required = {n for n in kit if n.endswith((".py", ".sh", ".example"))}
    require(len(required) == 19, "Source coverage")
    for name in required:
        require(digest(CODE / "LocalTau" / name) == kit[name], name)
    print("Verified the original kit's 18 scripts and configuration template.", flush=True)
    with zipfile.ZipFile(RESULT / ZIP) as z:
        wanted = set(files) | {"SHA256SUMS"}
        names = {"LocalTau_Results/" + name for name in wanted}
        require(len(z.namelist()) == len(names) and set(z.namelist()) == names, "ZIP inventory")
        for name in wanted:
            require(z.read("LocalTau_Results/" + name) == (RESULT / name).read_bytes(), name)
    with (RESULT / "anonymous.csv").open(newline="", encoding="utf-8") as h:
        rows = list(csv.DictReader(h))
    audit = json.loads((RESULT / "audit.json").read_bytes())
    require(Counter(r["arm"] for r in rows) == {"ar": 256, "single104": 4480}, "Arm totals")
    for gpu in ("0", "1"):
        counts = Counter(r["phase"] for r in rows if r["gpu"] == gpu)
        require(counts == {"07_tau": 1856, "09_retest": 512}, "Per-card totals")
    require(audit["stages"]["00_qual"]["count"] == 448, "Qualification summary")
    require(sum(int(r["rounds"] or 0) for r in rows) == audit["rounds"] == 790309, "Delivered rounds")
    require(audit["repeated_sequences"] == 768 and audit["trajectory_changes"] == 0, "Repeat summary")
    print("Matched 38 ZIP members, 4,736 requests and 790,309 delivered rounds.", flush=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", NVIDIA_VISIBLE_DEVICES="none",
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", MKL_NUM_THREADS="1")
    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(RESULT / ZIP) as z:
            z.extractall(tmp)
        run = Path(tmp) / "LocalTau_Results"
        for script in ("recompute_public.py", "render_detail.py"):
            subprocess.run([sys.executable, "-B", script], cwd=run, env=env, check=True)
        check_manifest(run / "SHA256SUMS")
        require((run / "REPORT.zh.md").read_bytes() == (run / "INTRO.zh.md").read_bytes() + b"\n" +
                (run / "DETAIL.zh.md").read_bytes(), "Report assembly")
    print("OK. GPU-only checks are recorded in audit.json, not repeated by this program.")


if __name__ == "__main__":
    main()
