"""Read-only validation of the public CPU release. No access to models or prompts."""
import csv
import gzip
import hashlib
import json
import math
import sys
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "DraftLatch_P0_Results"
ENGINE = ROOT.parents[1] / "deployment_variants" / "20261229" / ROOT.name / "engine"
sys.path.insert(0, str(DATA))
import score


def read_json(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest(path):
    for line in path.read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        file = path.parent / name
        assert file.resolve().is_relative_to(path.parent.resolve())
        assert sha(file) == digest, file.name


def verify_files(receipt):
    manifest(DATA / "SHA256SUMS")
    manifest(ENGINE / "CHECKSUMS.sha256")
    assert receipt["protocol"]["package"] == sha(ENGINE / "CHECKSUMS.sha256")
    assert receipt["protocol"]["jobs"] == sha(ENGINE / "plan.csv")
    assert receipt["protocol_sha256"] == read_json(DATA / "run_info.json")["protocol"]
    for filename in ("score.py", "design.py"):
        assert sha(ENGINE / filename) == sha(DATA / filename)
    archive = ROOT / "DraftLatch_P0_Results.zip"
    assert sha(archive) == receipt["zip_sha256"]
    with zipfile.ZipFile(archive) as z:
        names = {p.relative_to(ROOT).as_posix() for p in DATA.rglob("*") if p.is_file()
                 and "__pycache__" not in p.parts and not p.name.startswith(".")}
        assert len(z.namelist()) == len(names) and set(z.namelist()) == names
        for name in names:
            assert z.read(name) == (ROOT / name).read_bytes(), name
    print("PASS archive, engine, protocol and queue fingerprints")


def verify_rows(rows, receipt):
    jobs = {j["job_id"]: j for j in score.inventory(False)}
    assert len(rows) == len(jobs) == receipt["requests"] == 3624
    assert receipt["verified"] and receipt["private_verify_exit"] == 0
    assert receipt["routing"] == {"9B": 0, "4B": 1}
    indexed = {}
    for row in rows:
        ident = row["job_id"]
        job = jobs.pop(ident)
        assert all(str(v) == row[k] for k, v in job.items())
        assert row["arm"] == score.normal(row["method"])
        assert int(row["gpu"]) == receipt["routing"][row["model"]]
        assert row["stop"] in ("stop", "length")
        indexed[ident] = row
    assert not jobs
    for g in ("0", "1"):
        counts = Counter(j["stage"] for j in rows if j["gpu"] == g)
        assert counts == receipt["per_card"][g] == dict(qual=132, main=1088, cost=528, profile=64)
        assert sum(counts.values()) == receipt["per_gpu"] == 1812
    assert sum(j["arm"] != "ar" for j in rows) == receipt["speculative_matches"] == 3456
    refs = {(j["model"], j["key"]): (j["decode"], j["stop"]) for j in rows
            if j["arm"] == "ar" and j["stage"] == "main"}
    checks = [j for j in rows if j["arm"] != "ar" and j["stage"] == "main"]
    assert len(refs) == 128 and len(checks) == 2048
    for j in checks:
        assert refs[j["model"], j["key"]] == (j["decode"], j["stop"])
    flags = receipt["gpu1_possible_overlap_jobs"]
    assert len(flags) == len(set(flags)) == 36 and all(indexed[j]["gpu"] == "1" for j in flags)
    assert Counter(indexed[j]["stage"] for j in flags) == dict(main=11, cost=24, qual=1)
    print("PASS 3624 jobs, main matched lengths and stops, all overlap flags retained")
    return indexed


def verify_rounds(indexed):
    fields = "job_id index before k accepted actual_output calls forced_cap wait_ns switch_ns wall_ns"
    totals = {j: [0]*6 for j in indexed}
    with gzip.open(DATA / "rounds.csv.gz", "rt", newline="") as stream:
        reader = csv.reader(stream)
        assert next(reader) == fields.split()
        for job, *values in reader:
            i, start, k, accepted, emitted, calls, cap, wait, switch, wall = map(int, values)
            state = totals[job]
            assert i == state[0] and start == state[1]+1
            assert 0 <= accepted <= k <= 15 and k >= 1 and 0 < emitted <= accepted + 1
            assert 0 <= calls <= 14 and cap in (0, 1) and min(wait, switch) >= 0 and wall > 0
            state[0] += 1
            state[1] += emitted
            state[2] += k
            state[3] += accepted
            state[4] += calls
            state[5] += cap
    columns = ("rounds", "decode", "proposed", "accepted", "calls", "forced_cap")
    for job, row in indexed.items():
        if row["arm"] == "ar":
            assert not any(totals[job])
        else:
            assert totals[job] == [int(row[k]) for k in columns], job
    n = sum(v[0] for v in totals.values())
    assert n == 1516240
    print("PASS", n, "emitting rounds reconciled with request totals")


def compare(name, expected):
    original = score.rows(DATA / (name + ".csv") if name != "joint_comparison"
                          else ROOT / "joint_comparison.csv")
    assert len(expected) == len(original)
    maximum = 0
    for x, y in zip(original, expected):
        assert x.keys() == y.keys()
        for col, value in y.items():
            if x[col] == str(value):
                continue
            assert isinstance(value, (float, np.floating)), (name, col)
            diff = abs(float(x[col]) - value)
            assert math.isfinite(diff) and diff < 1e-9, (name, col, diff)
            assert f"{float(x[col]):.3f}" == f"{value:.3f}", (name, col)
            maximum = max(maximum, diff)
    print(f"PASS {name}: {len(original)} rows, max absolute numeric difference {maximum:.3g}")


def joint(rows):
    # Reuse the published resampling sequence, including the intervening cost panel.
    rng = np.random.default_rng(446)
    for model, dataset in score.product(score.MODELS, score.SPEED):
        block = [j for j in rows if j["model"] == model and j["dataset"] == dataset]
        by = {(j["key"], j["arm"]): j for j in block if j["stage"] == "main"}
        keys = sorted({u for u, _ in by})
        assert len(keys) == 32
        table = {}
        for g in "01":
            units = [u for u in keys if by[u, "ar"]["shard"] == g]
            weights = score.weights(units, [by[u, "ar"]["stratum"] for u in units], rng, score.B)
            for arm in ["fixed", "joint1", "jointOLS", "K15", "single104"]:
                times = np.array([[float(by[u, arm][k]) for k in ("decode", "seconds", "total")]
                                  for u in units])
                x, y, z = (weights @ times).T
                table[g, arm] = x/y, (x+len(units))/z
        for num, den in [("joint1", "single104"), ("jointOLS", "K15"), ("single104", "K15"),
                         ("joint1", "fixed"), ("single104", "fixed"), ("jointOLS", "fixed")]:
            same = sum(by[u, num]["trajectory"] == by[u, den]["trajectory"] for u in keys)
            result = dict(model=model, dataset=dataset, numerator=num, denominator=den, same_path=same)
            for i, label in enumerate(["decode", "e2e"]):
                ratios = [table[g, num][i]/table[g, den][i] for g in "01"]
                delta = 100*(score.means(ratios)-1)
                result[label+"_pct"] = delta[0]
                result[label+"_lo95"], result[label+"_hi95"] = score.ci(delta)
            yield result
        meta = {j["key"]: j["shard"]+j["stratum"] for j in block
                if j["stage"] == "cost" and j["arm"] != "ar"}
        score.weights(sorted(meta), [meta[u] for u in sorted(meta)], rng, score.B)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    receipt = read_json(ROOT / "acceptance.json")
    verify_files(receipt)
    rows = score.rows(DATA / "requests.csv")
    verify_rounds(verify_rows(rows, receipt))
    result = score.derive(rows)
    for name, entries in result.items():
        compare(name, entries)
    compare("joint_comparison", list(joint(rows)))
    assert (DATA / "REPORT.zh.md").read_bytes() == score.render(result)
    assert (DATA / "tables.tex").read_bytes() == score.latex(result)
    print("PASS byte-identical report and LaTeX tables")
