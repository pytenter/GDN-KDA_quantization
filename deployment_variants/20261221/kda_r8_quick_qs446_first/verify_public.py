"""Read-only verification of the released KDA R8 QuickSweep data (CPU only)."""
import hashlib
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import plan

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[2] / "results"
DATA = RESULTS / HERE.name
P41 = RESULTS / "kda_r8_p41_p42_20261221_0949"
P43 = HERE.parent / "kda_r8_p43_p44_20261221_1515"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def manifest(path):
    return dict(line.split("  ", 1)[::-1] for line in path.read_text().splitlines())


def run(path, *args):
    subprocess.run([sys.executable, "-B", path, *args], check=True, cwd=path.parent)


def verify_source(tmp):
    original = manifest(HERE / "original.sha256")
    released = manifest(HERE / "SHA256SUMS")
    assert set(original) - set(released) == {"KDA_R8_QuickSweep_Codex.md", "README.md"}
    for name, digest in released.items():
        assert sha(HERE / name) == digest == original[name], name
    pins = load(HERE / "source_pins.json")
    assert len(pins) == 7
    for name, digest in pins.items():
        assert sha(P43 / name) == digest, name
    run(HERE / "checks.py")
    rows = plan.readrows(P41 / "requests.csv")
    points = plan.panel(rows)
    plan.write(tmp / "panel.csv", points)
    assert sha(tmp / "panel.csv") == released["panel.csv"]
    return points


def verify_phase(tmp, phase, points, methods, expected):
    root = DATA / phase
    proof = load(root / "audit.json")
    assert proof["integrity"] == "all" and proof["a1_sha_ok"]
    assert proof["source_sha"] == sha(HERE / "original.sha256")
    jobs = plan.jobs(points, phase, methods)
    plan.write(tmp / "jobs.csv", jobs)
    assert len(jobs) == expected and sha(tmp / "jobs.csv") == proof["jobs_sha"]
    meta = proof["totals"]
    assert meta["A1_match"] == meta["requests"] == meta["length"] + meta["stop"] == expected
    engines = plan.readrows(root / "engine.csv")
    assert len(engines) == 2 and {e["card"] for e in engines} == set("AB")
    assert all(e["passed"] == "1" and e["engine"] == "0.5.19" for e in engines)
    rows = plan.readrows(root / "rates.csv")
    assert len(rows) == 4 * len(methods)
    assert sum(int(r["requests"]) for r in rows) == expected
    assert sum(int(r["rounds"]) for r in rows) == meta["rounds"]
    for r in rows:
        n = int(r["rounds"])
        assert n == sum(int(r[f"k{k}"]) for k in range(1, 16))
        assert math.isclose(float(r["tokens_per_round"]) * 1e6 / float(r["us_per_round"]),
                            float(r["decode_tps"]), abs_tol=1e-8)
    print(phase, len(methods), "methods,", expected, "requests,", meta["rounds"], "rounds")


def main():
    if not __debug__:
        raise SystemExit("Run without Python optimization so all checks are enabled.")
    for name, digest in manifest(DATA / "SHA256SUMS").items():
        assert sha(DATA / name) == digest, name
    with tempfile.TemporaryDirectory() as base:
        tmp = Path(base)
        points = verify_source(tmp)
        verify_phase(tmp, "screen", points, list(plan.variants()), 352)
        winners = load(DATA / "screen" / "selection.json")["shortlist"]
        assert winners == ["S1a100", "D"]
        verify_phase(tmp, "confirm", points, ["Native3", *winners], 48)
        out = tmp / "rebuild"
        shutil.copytree(DATA, out)
        generated = ["REPORT.md", "REPORT.html"] + [
            f"{p}/{name}.csv" for p in ("screen", "confirm") for name in ("methods", "band_metrics")
        ]
        for name in generated:
            (out / name).unlink()
        run(out / "scripts/publish_summary.py", out)
        run(out / "scripts/render_summary.py", out)
        for name in generated:
            if name.endswith(".csv"):
                saved, rebuilt = (plan.readrows(f / name) for f in (DATA, out))
                assert len(saved) == len(rebuilt)
                for a, b in zip(saved, rebuilt):
                    assert a.keys() == b.keys()
                    for k in a:
                        assert a[k] == b[k] or math.isclose(float(a[k]), float(b[k]), abs_tol=1e-9), (name, k)
            else:
                assert sha(out / name) == sha(DATA / name), name
    print("PASS: source, schedule, timing aggregates, rankings and reports")


if __name__ == "__main__":
    main()
