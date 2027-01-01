"""Offline verification of the Bench4090 source, measured schedule and released paired results."""
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

if not __debug__:
    raise SystemExit("Run without -O; the upstream checks require assertions.")
HERE = Path(__file__).resolve().parent
KIT = HERE / "Bench4090"
RESULT = HERE.parents[2] / "results" / HERE.name
ZIP = RESULT / "DraftLatch_Bench4090_Results.zip"
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1",
           OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1",
           PYTHONDONTWRITEBYTECODE="1")
ENV.pop("PYTHONOPTIMIZE", None)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest(path):
    entries = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        h, name = line.split("  ", 1)
        assert name not in entries and not Path(name).is_absolute() and ".." not in Path(name).parts
        entries[name] = h
    return entries


def verify(root, entries):
    for key, h in entries.items():
        assert digest(root / key) == h, key


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def execute(root, *args):
    subprocess.run([sys.executable, "-B", *args], cwd=root, check=True, env=ENV)


def verify_code():
    private = manifest(HERE / "RUNTIME.sha256")
    public = manifest(KIT / "SHA256SUMS")
    del private["DraftLatch_Bench4090_Codex.md"]
    assert private == public and len(public) == 25
    verify(KIT, public)
    patch = manifest(RESULT / "patch02.sha256")
    protocol = json.loads((RESULT / "share/protocol.json").read_bytes())
    assert digest(HERE / "RUNTIME.sha256") == patch["Bench4090_02/SHA256SUMS"] == protocol["package"]
    assert patch["Bench4090_02/staging.py"] == public["staging.py"]
    assert patch["staging02.diff"] == digest(RESULT / "staging02.diff")
    assert protocol["manifest"] == public["panel/manifest.csv"]
    assert (protocol["controller"], protocol["tau"], protocol["kmax"], protocol["cap"]) == (
        "single104", 0.4, 15, 1024)
    execute(KIT, "cli.py", "check")


def verify_timing():
    sys.path.insert(0, str(KIT))
    import suite
    panel = {r["id"]: r for r in suite.check()}
    strata = read_csv(RESULT / "strata.csv")
    assert len(panel) == len(strata) == 354
    assert set(panel) == {v["id"] for v in strata}
    groups = set()
    for row in strata:
        doc = panel[row["id"]]
        assert (doc["split"], doc["suite"]) == (row["split"], row["suite"])
        groups.add(((doc["suite"], doc["stratum"]), row["stratum"]))
    assert len(groups) == len({k for k, v in groups}) == len({v for k, v in groups})
    actual = read_csv(RESULT / "extra/timing.csv")
    keys = ("phase", "model", "dataset", "unit", "slot", "arm")
    expected = [r for phase in ("01_pilot", "02_holdout") for gpu in ("0", "1")
                for r in suite.schedule(phase, gpu)]
    assert len(expected) == len(actual) == 2124
    for i, (job, obs) in enumerate(zip(expected, actual)):
        assert all(job[k] == obs[k] for k in keys), i
        assert 0 < int(obs["output_tokens"]) <= int(job["cap"])
        assert obs["stop"] in ("length", "stop")
        assert 0 <= float(obs["decode_seconds"]) <= float(obs["seconds"]) < math.inf
    runtime = read_csv(RESULT / "extra/runtime.csv")
    assert len(runtime) == len({(r["stage"], r["gpu"]) for r in runtime}) == 6
    for r in runtime:
        n = suite.STAGES[r["stage"]] // 2
        assert suite.CARDS[r["gpu"]] == r["model"]
        assert int(r["requests"]) == n and int(r["exact_sd"]) == n * 2 // 3
    print("PASS: 354 panel entries, assigned methods and order for all 2124 measured jobs.", flush=True)


def verify_package():
    verify(RESULT, manifest(Path(str(ZIP) + ".sha256")))
    hashes = manifest(RESULT / "SHA256SUMS")
    verify(RESULT, hashes)
    expected = set(hashes) | {"SHA256SUMS"}
    assert len(expected) == 33
    prefix = "DraftLatch_Bench4090_Results/"
    with zipfile.ZipFile(ZIP) as z:
        assert len(z.namelist()) == len(expected)
        assert set(z.namelist()) == {prefix + key for key in expected}
        assert z.testzip() is None
        for key in expected:
            assert z.read(prefix + key) == (RESULT / key).read_bytes(), key
    print("PASS: release ZIP matches all 33 original files.", flush=True)


if __name__ == "__main__":
    verify_package()
    verify_code()
    verify_timing()
    execute(RESULT, "recheck.py")
    with tempfile.TemporaryDirectory() as tmp:
        output = Path(tmp) / "sensitivity.csv"
        execute(RESULT, "review_intervals.py", "share", "strata.csv", output)
        for a, b in zip(read_csv(output), read_csv(RESULT / "RB_cluster_sensitivity.csv"), strict=True):
            assert a.keys() == b.keys()
            for k, v in a.items():
                if k.startswith("cluster_"):
                    assert math.isclose(float(v), float(b[k]), abs_tol=1e-8)
                else:
                    assert v == b[k]
    print("PASS: both RoleBench duplicate-rendering sensitivity checks.")
