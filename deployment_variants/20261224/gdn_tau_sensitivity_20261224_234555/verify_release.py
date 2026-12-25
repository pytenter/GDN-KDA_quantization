"""Check the frozen public snapshot on CPU. No credentials, model or GPU required."""
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
from subprocess import run
import sys
from tempfile import TemporaryDirectory

CODE = Path(__file__).resolve().parent
KIT = CODE / "TAU_Sensitivity"
RESULTS = CODE.parents[2] / "results" / CODE.name


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def manifest(path):
    records = {}
    for line in path.read_text().splitlines():
        h, name = line.split("  ", 1)
        assert not Path(name).is_absolute() and ".." not in Path(name).parts
        assert name not in records
        records[name] = h
    return records


def verify_files():
    for root in (CODE, RESULTS, KIT, RESULTS / "tables"):
        for name in ("RELEASE.sha256", "CHECKSUMS.sha256"):
            if (name == "RELEASE.sha256" and root not in (CODE, RESULTS)) or (
                name == "CHECKSUMS.sha256" and root == CODE
            ):
                continue
            for entry, h in manifest(root / name).items():
                assert digest(root / entry) == h, entry
    orig = manifest(CODE / "original_package.sha256")
    actual = manifest(KIT / "CHECKSUMS.sha256")
    assert orig.keys() - actual.keys() == {"README.md", "TAU_Sensitivity_Codex.md"}
    adapter = "runtime/short/adapter.py"
    assert {p for p in actual if orig.get(p) != actual[p]} == {adapter}
    receipt = read(RESULTS / "audit/audit-verification.json")
    assert orig[adapter] == receipt["old"] and actual[adapter] == receipt["corrected"]
    fixed = (KIT / adapter).read_bytes()
    line = b"counter['second_turn']==sum(j['turn']=='2' for j in jobs)==160"
    assert fixed.count(line) == 1
    assert sha256(fixed.replace(line, b"counter['second_turn']==80")).hexdigest() == orig[adapter]
    assert not receipt["clocks_changed"] and not receipt["engine_changed"]
    short = (KIT / "jobs.csv").read_bytes().splitlines(keepends=True)
    assert sha256(b"".join([short[0]] + [s for s in short[1:] if b",short," in s])).hexdigest() == receipt["jobs_sha"]
    assert receipt["verification"] == read(RESULTS / "audit/short/recheck.json")
    for name in ("jobs.csv", "panel.csv", "data/source_panel.csv", "plan.py",
                 "tau9_spec.py", "score.py", "recompute.py", "recheck.py"):
        assert digest(RESULTS / name) == actual[name], name


def verify_counts():
    done = read(RESULTS / "DONE.json")
    assert done == dict(verified=True, models=2, ar=96, speculative=864, requests=960,
                        report=digest(RESULTS / "tables/REPORT.md"))
    data = rows(RESULTS / "paired_times.csv")
    assert len(data) == len({x["job_id"] for x in data}) == 960
    post = read(RESULTS / "audit/post.json")
    assert post["verified"] and (post["ar"], post["sd"]) == (96, 864)
    for phase, n, qual in (("short", 640, 120), ("speed", 320, 160)):
        part = [x for x in data if x["scope"] == phase]
        folder = RESULTS / "audit" / phase
        raw = read(folder / "audit_raw.json")
        assert read(folder / "COMPLETED.json") == dict(
            audit=digest(folder / "audit_raw.json"), scope=phase, requests=n)
        assert len(part) == raw["physical"] == n
        assert all(raw[k + "_ok"] for k in ("a1", "identity", "coverage", "timing", "policy", "graph"))
        for gpu in ("0", "1"):
            assert sum(x["gpu"] == gpu for x in part) == n // 2
        rc = read(folder / "recheck.json")
        assert rc["passed"] and rc["scope"] == phase
        counts = raw["counts"]
        assert all(counts[k] == rc[k] for k in ("requests", "packets", "rounds"))
        assert counts["requests"] == n
        assert counts["A1"] == sum(x["arm"] == "AR" for x in part) == n // 10
        assert counts["second_turn"] == sum(x["turn"] == "2" for x in part) == (160 if phase == "short" else 0)
        for k in ("rounds", "output_tokens"):
            assert counts[k] == sum(int(x[k] or 0) for x in part), k
        stage = post["stages"][phase]
        assert stage["qualAR"] + stage["qualSD"] == qual
        assert sum(x["req"] for x in read(folder / "qualification.json").values()) == qual
        assert (stage["runAR"], stage["runSD"]) == (n // 10, n * 9 // 10)
        assert stage["checks"] == 4 * 18630 and stage["bindings"] == 8
    anchors = rows(RESULTS / "tables/anchor_check.csv")
    key = lambda x: tuple(x[k] for k in ("model", "dataset", "unit", "turn", "gpu"))
    assert len(anchors) == len({key(x) for x in anchors}) == 96
    assert {key(x) for x in anchors} == {key(x) for x in data if x["arm"] == "T40"}
    for k in ("input_ok", "output_ok", "policy_ok"):
        assert post["anchors"][k] == 96 and all(x[k] == "1" for x in anchors)
    print("PASS 960 measured requests, 280 qualification requests excluded, 96 T40 summaries")


def main():
    if not __debug__:
        raise RuntimeError("Run without -O")
    verify_files()
    verify_counts()
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    for k in ("PREVIOUS", "PYTHONOPTIMIZE", "PYTHONPATH"):
        env.pop(k, None)
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "TAU_Sensitivity_Results").symlink_to(RESULTS, target_is_directory=True)
        env.update(RUN=str(RESULTS), WK=tmp)
        for script in (KIT / "selftest.py", RESULTS / "recompute.py",
                       CODE / "extra_report.py", CODE / "view_report.py"):
            run([sys.executable, "-B", str(script)], env=env, cwd=tmp, check=True)
        for name in ("SUPPLEMENT.zh.md", "TAU_Report.html"):
            assert digest(root / name) == digest(RESULTS / name), name
    print("PASS public release. Private token checks are attested by the server receipts.")


if __name__ == "__main__":
    main()
