"""CPU-only verification of the DL1536 release. All writes go to a temporary tree."""
import argparse
import csv
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

if not __debug__:
    raise RuntimeError("Do not disable assertions")
here = Path(__file__).resolve().parent
kit = here / "DL1536_4090"
result = here.parents[2] / "results" / here.name
env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="",
           OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1",
           VECLIB_MAXIMUM_THREADS="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
env.pop("PYTHONOPTIMIZE", None)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_list(folder):
    names = set()
    for line in (folder / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        p = folder / name
        assert p.resolve().is_relative_to(folder.resolve()) and name not in names, name
        assert sha(p) == digest, name
        names.add(name)
    return names


def rows(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def unpack(pack, expected, parent):
    assert sha(pack) == expected == Path(str(pack) + ".sha256").read_text().split()[0]
    with zipfile.ZipFile(pack) as z:
        paths = z.namelist()
        assert len(paths) == len(set(paths)) and z.testzip() is None
        assert all((parent / name).resolve().is_relative_to(parent.resolve()) for name in paths)
        z.extractall(parent)
    dest = parent / pack.stem.removesuffix("_Review")
    files = check_list(dest) | {"SHA256SUMS"}
    assert {dest.name + "/" + n for n in files} == set(paths)
    return dest, files


def run(cwd, script, *args):
    subprocess.run([sys.executable, "-B", script, *args], cwd=cwd, env=env, check=True)


def verify(tmp, history):
    original = (result / "runner.SHA256SUMS").read_text().splitlines()
    public = (kit / "SHA256SUMS").read_text().splitlines()
    assert public == [s for s in original if not s.endswith("  DL1536_Codex.md")]
    assert len(check_list(kit)) == 31 and len(original) == 32
    assert sha(kit / "jobs.csv") == "f6b750ae024e5431b37da4957c56046eef0f1bcbcfb021fcb7e133d296487d48"
    run(kit, "cli.py", "check")
    base, names = unpack(result / "DraftLatch_Table2_Review.zip",
                         "95c32d7517ab187b472981905bdfeca2bf383b7e49d88cbeb79b83e8c010447c", tmp)
    for name in names:
        p = base / name
        if p.suffix == ".py":
            match = here / "validation" / p.name
        elif name.startswith("received/"):
            match = result / name
        else:
            match = result / "review" / ("bundle.SHA256SUMS" if name == "SHA256SUMS" else p.name)
        assert sha(p) == sha(match), name
    core, inner = unpack(base / "received/DL1536_Results.zip",
                         "8871a8c938d8f39cc97cb72d86a7d91a69042b8cb6f247833ef74b6083a4c4f8",
                         base / "received")
    for name in inner:
        assert sha(core / name) == sha(result / "received" / core.name / name), name
    proto = json.loads((core / "protocol.json").read_text())
    assert proto["package"] == sha(result / "runner.SHA256SUMS")
    assert proto["controller_sha"] == sha(kit / "controller104.py")
    assert proto["draws"] == 50000 and proto["qual"] == len(rows(kit / "qualification.csv")) == 32
    assert sha(kit / "jobs.csv") == sha(core / "jobs.csv")
    data = rows(core / "timings.csv")
    assert len(data) == len({r["job_id"] for r in data}) == 1536
    assert Counter((r["phase"], r["model"], r["gpu"]) for r in data) == {
        (phase, m, gpu): n for phase, n in [("01_short", 640), ("02_speed8", 128)]
        for gpu, m in [("0", "9B"), ("1", "4B")]}
    assert sum(r["arm"] == "ar" for r in data) == 384
    assert all(r["audit_ok"] == r["ids_equal"] == "1" for r in data)
    changes = rows(core / "cross_run.csv")
    assert len(changes) == 384
    assert Counter(r["dataset"] for r in changes if r["changed_fields"]) == {"8K": 64}
    print("PASS archives, manifests, assignments, 384 AR and 1152 speculative audit flags.")
    print("Cross-run count changes: 64/384, all SPEED 8K. No private sequences included.", flush=True)
    run(core, "verify.py")
    run(base, "review/paired_metrics.py", core)
    run(base, "review/render.py")
    run(base, "review/typeset.py")
    for name in ("intervals.csv", "REPORT.zh.md", "Table2.tex", "workloads.tex"):
        assert sha(base / "review" / name) == sha(result / "review" / name), name
    if history:
        (base / "DL1536_4090/data").mkdir(parents=True)
        shutil.copyfile(kit / "data/reuse.csv", base / "DL1536_4090/data/reuse.csv")
        run(base, "check_prior.py", history.resolve())
        assert sha(base / "historical_table.csv") == sha(result / "review/historical_table.csv")
    print("PASS regenerated intervals, Chinese report and LaTeX. History checked:", bool(history))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--history", type=Path, help="Git clone containing commit 6fe1c59")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as scratch:
        verify(Path(scratch), args.history)
