"""Verify both sanitized TAU40 trials without network access, CUDA or private files."""
from pathlib import Path
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile

SOURCE = Path(__file__).resolve().parent
DATA = SOURCE.parents[2] / "results" / SOURCE.name


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def check_files(root):
    seen = set()
    for line in (root / "CHECKSUMS.sha256").read_text().splitlines():
        expected, name = line.split("  ", 1)
        path = (root / name).resolve()
        assert path.is_relative_to(root) and path not in seen, name
        assert sha(path) == expected, path
        seen.add(path)
    assert seen, root
    return len(seen)


def run(script, *paths):
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    return subprocess.check_output([sys.executable, "-B", SOURCE / script, *paths], env=env)


def compare_table(new, given):
    with new.open(newline="") as a, given.open(newline="") as b:
        for i, (row, want) in enumerate(zip(csv.reader(a), csv.reader(b), strict=True)):
            for j, (value, expected) in enumerate(zip(row, want, strict=True)):
                if value != expected:
                    assert math.isclose(float(value), float(expected), abs_tol=1e-8,
                                        rel_tol=1e-10), (new.name, i, j, value, expected)


def verify_run(label, index, tmp, identity):
    trial = DATA / label
    public = trial / "public"
    check_files(public)
    status = read(trial / "status.json")
    assert status["state"] == "DONE" and status["requests"] == 2880
    for name, digest in read(trial / "DONE.json").items():
        assert sha(public / name) == digest, name
    audit = read(public / "audit_raw.json")
    assert audit["physical"] == 2880 and audit["counts"]["A1"] == 192
    for key in ("a1", "coverage", "graph", "identity", "policy", "timing"):
        assert audit[key + "_ok"] is True
    assert audit["protocol"] == identity["protocols"][index]
    plan = read(public / "queue.json")
    for name in ("jobs", "selection"):
        table = name + ".csv"
        assert sha(public / table) == plan[name + "_sha256"] == sha(
            SOURCE / "GDN_TAU40_CrossTask" / table)
    unique = set()
    for gpu in ("0", "1"):
        table = f"gpu{gpu}.csv"
        assert sha(public / table) == audit["sha256"][table]
        with (public / table).open(newline="") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 1440
        for row in rows:
            assert row["run_id"] == audit["run_id"] and row["protocol"] == audit["protocol"]
            assert row["fresh"] == row["ids_equal"] == "1" and row["gpu"] == gpu
            unique.add(row["raw_sha"])
    assert len(unique) == 2880
    assert sha(SOURCE / "code/independent.py") == sha(public / "independent.py")
    computed = json.loads(run("code/independent.py", public))
    assert computed["stats_match"] and computed["max_absolute_error"] < 1e-8
    for saved in (trial / "local_check.json", public / "independent.json"):
        for k, v in read(saved).items():
            if k != "max_absolute_error":
                assert computed[k] == v, (label, k)
    print(label, computed["n"], "requests,", computed["comparisons"],
          "checks, max error", computed["max_absolute_error"], flush=True)
    out = tmp / label
    out.mkdir()
    (out / "public").symlink_to(public, target_is_directory=True)
    run("against_cv.py", public, out)
    run("audit_rank.py", public, out)
    for name in ("vs_cv.csv", "audit_order.csv", "audit_rank.csv"):
        compare_table(out / name, trial / name)
    return unique


def main():
    if not __debug__:
        raise RuntimeError("Run without -O or PYTHONOPTIMIZE")
    print("Checksums:", check_files(SOURCE), "source files,", check_files(DATA), "result files")
    identity = read(DATA / "analysis/identity.json")
    assert identity["reused_formal_requests"] == 0
    assert all(identity["same_" + item] for item in
               ("devices", "modules", "inputs", "queue", "policies", "parameters"))
    with tempfile.TemporaryDirectory(prefix="tau40-") as directory:
        tmp = Path(directory)
        first = verify_run("first", 0, tmp, identity)
        repeat = verify_run("repeat", 1, tmp, identity)
        assert first.isdisjoint(repeat)
        run("replicate.py", DATA / "first/public", DATA / "repeat/public", tmp / "analysis")
        for name in ("effects_both.csv", "paired_requests.csv"):
            compare_table(tmp / "analysis" / name, DATA / "analysis" / name)
        check = read(tmp / "analysis/replication.json")
        assert check == read(DATA / "analysis/replication.json")
        assert check["total_pairs"] == 2880 and check["round_traces_compared"] == 2688
        assert not check["changed"] and not check["round_trace_differences"]
        assert check["repeat_fold_changes"] == 0
        run("review.py", tmp)
        run("paper.py", tmp)
        for path in ("COMPARISON.md", "output/pdf/comparison-tables.tex"):
            assert (tmp / path).read_text() == (DATA / path).read_text(), path
    print("PASS | 5760 receipts | 2880 matched pairs | 2688 matching speculative traces")


if __name__ == "__main__":
    main()
