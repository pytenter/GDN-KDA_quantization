"""Verify the published DL8 bundle and recompute from scalar timing data. CPU only."""
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

if not __debug__:
    raise SystemExit("Run without -O to enable assertions")
HERE = Path(__file__).resolve().parent
KIT = HERE / "DL8_4090"
RESULTS = HERE.parents[2] / "results" / HERE.name
UNPACKED = RESULTS / "release"
BUNDLE = RESULTS / "DL8_4090_Results.zip"
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1",
           OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
           VECLIB_MAXIMUM_THREADS="1")
ENV.pop("PYTHONOPTIMIZE", None)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(f):
    with f.open(encoding="utf-8-sig", newline="") as src:
        return list(csv.DictReader(src))


def load(path):
    return json.loads(path.read_bytes())


def checks(path, verify=True):
    data = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        code, key = line.split("  ", 1)
        assert not Path(key).is_absolute() and ".." not in Path(key).parts and key not in data
        if verify:
            assert sha(path.parent / key) == code, key
        data[key] = code
    return data


def call(root, *args):
    subprocess.run([sys.executable, "-B", *args], cwd=root, env=ENV, check=True)


def check_files():
    audit = load(RESULTS / "audit.json")
    assert audit["checks_passed"] is True and audit["requires_review"] == []
    assert (audit["ar"], audit["matched_sd"]) == (480, 4640)
    assert len(checks(RESULTS / "EXTRA.sha256")) == 2
    assert checks(RESULTS / (BUNDLE.name + ".sha256")) == {BUNDLE.name: audit["zip_sha256"]}
    assert sha(BUNDLE) == "e8421eb1449d43b27680700970351ef792e0dc998fef17c962b62371e07e7115"
    original = checks(UNPACKED / "runner.SHA256SUMS", verify=False)
    public = checks(KIT / "SHA256SUMS")
    assert len(public) == 27
    assert set(original) - set(public) == {"DL8_4090_Codex.md"}
    assert {k for k, v in public.items() if original[k] != v} == {"site.env.example"}
    for name in ("panel/manifest.csv", "panel/sources.json", "verify.py"):
        assert sha(UNPACKED / name) == public[name]
    protocol = load(UNPACKED / "share/protocol.json")
    assert sha(UNPACKED / "runner.SHA256SUMS") == protocol["package"]
    assert protocol["card_map"] == {"0": "9B", "1": "4B"}
    assert protocol["choices"] == audit["selected"]
    assert (protocol["tau"], protocol["kmax"], protocol["cap"]) == (0.4, 15, 1024)
    assert protocol["stages"] == audit["stages"] == {
        "00_qual": 176, "01_dev": 2560, "02_holdout": 2560}
    assert load(UNPACKED / "share/telemetry.json") == audit["telemetry"]
    checks(UNPACKED / "share/SHA256SUMS")
    print("PASS: measured scripts, protocol, audit and original ZIP digest.", flush=True)
    return protocol


def check_schedule(protocol):
    sys.path.insert(0, str(KIT))
    import suite
    jobs = [j for phase in ("01_dev", "02_holdout") for g in ("0", "1")
            for j in suite.schedule(phase, g, protocol["choices"])]
    measured = rows(UNPACKED / "share/timings.csv")
    assert len(jobs) == len(measured) == 5120
    keys = ("phase", "model", "unit", "dataset", "arm", "actual_arm", "slot")
    for i, (job, record) in enumerate(zip(jobs, measured, strict=True)):
        assert all(job[k] == record[k] for k in keys), i
        assert record["ids_equal"] == "1" and record["stop"] in ("length", "stop")
    assert sum(r["arm"] == "ar" for r in measured) == 480
    actual, _ = suite.select([r for r in measured if r["phase"] == "01_dev"])
    assert actual == protocol["choices"]
    print("PASS: all 5120 jobs in order, 480 AR references, 4640 speculative rows and 4 fixed depths.", flush=True)


def verify_archive():
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        dst = tmp / "release"
        extracted = {p.relative_to(UNPACKED).as_posix() for p in UNPACKED.rglob("*") if p.is_file()}
        with zipfile.ZipFile(BUNDLE) as z:
            assert len(z.namelist()) == len(extracted) == 14
            assert set(z.namelist()) == extracted and z.testzip() is None
            for name in extracted:
                assert z.read(name) == (UNPACKED / name).read_bytes()
            z.extractall(dst)
        call(dst, "verify.py", ".")
        # The second check writes its comparison CSV only to the temporary directory.
        call(tmp, HERE / "validation/recheck_dl8.py", dst)
        assert rows(tmp / "八方法吞吐对照.csv") == rows(RESULTS / "八方法吞吐对照.csv")
        print("PASS: 14 ZIP members and regenerated decode/end-to-end comparison CSV.")


if __name__ == "__main__":
    protocol = check_files()
    call(KIT, "cli.py", "check")
    check_schedule(protocol)
    verify_archive()
