"""Reconcile aggregate repetition data with public per-request and paired records."""
from collections import Counter, defaultdict
import csv, gzip, hashlib, json, math, statistics
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parent
if not __debug__:
    raise RuntimeError("Use Python without -O")


def records(name):
    with (root / (name + ".csv")).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def primary(band, name):
    file = root.parent / "receipts" / f"{band}_{name}.csv.gz"
    with gzip.open(file, "rt", encoding="utf8", newline="") as f:
        yield from csv.DictReader(f)


def equal(x, y):
    assert math.isclose(float(x), float(y), rel_tol=1e-10, abs_tol=1e-10), (x, y)


for line in (root / "checksums.sha256").read_text().splitlines():
    code, name = line.split("  ", 1)
    path = (root / name).resolve()
    assert root in path.parents and hashlib.sha256(path.read_bytes()).hexdigest() == code

cases, widths, results = {}, {}, {}
counts, starts = Counter(), defaultdict(set)
for band in ("speed8", "speed32"):
    for row in primary(band, "natural"):
        cases[row["key"], row["physical"], row["rep"]] = row
    for row in primary(band, "prefix"):
        if row["rep"] == "0":
            point = (row["key"], row["source"], row["generated"])
            widths[point, row["arm"]] = int(row["width"])
    for row in primary(band, "flags"):
        point = (row["key"], row["source"], row["generated"])
        left, right = row["a"], row["b"]
        a, b = sorted((widths[point, left], widths[point, right]))
        assert row["nested"] == "1" and (a == b) == (row["same_candidates"] == "1")
        group = "same" if a == b else "above" if a >= 4 else "below" if b < 4 else "across"
        populations = ["all"]
        if {left, right} == {"lean11", "svip-plus"}:
            populations.append("C9-11 vs S+1")
        for panel in populations:
            for length in (band, "both"):
                for tag in (["num"] if row["compatible"] == "1" else ["num", "diff"]):
                    index = (panel, length, group, tag)
                    counts[index] += 1
                    starts[index].add(point)

assert len(cases) == 2560 and len(widths) == 1061 * 19
for r in records("boundary"):
    for tag in ("num", "diff"):
        key = (r["panel"], r["band"], r["mark"], tag)
        assert counts[key] == int(r["pairs_" + tag])
        assert len(starts[key]) == int(r["starts_" + tag])
assert len(records("cross_mismatches")) == counts["all", "both", "across", "diff"]
outputs = records("output")
for r in outputs:
    a, b = (cases[r["key"], r["arm"], rep] for rep in ("0", "1"))
    assert (a["out_sha"] == b["out_sha"]) == (r["equal"] == "True")
    assert a["length"] == r["n"] and a["cap"] == r["cap"]
    equal(a["dup4"], r["dup4"])
    equal(b["dup4"], r["dup4"])
for r in records("overview"):
    rows = [v for v in outputs if v["group"] == r["group"] and v["arm"] == r["arm"]]
    assert len(rows) == int(r["keys"]) == 32
    for col in ("dup4", "dup16", "dup64"):
        equal(100 * statistics.mean(float(x[col]) for x in rows), r[col])
deltas = records("deltas")
for row in deltas:
    a, b = (cases[row["key"], m, "0"] for m in ("lean11", row["b"]))
    equal(float(a["dup4"]) - float(b["dup4"]), row["delta"])
for row in records("intervals"):
    data = np.array([[float(v["delta"]), float(v["common_delta"])] for v in deltas
                     if v["group"] == row["group"] and v["b"] == row["comparator"]]) * 100
    assert data.shape == (32, 2)
    ind = np.random.default_rng(446).integers(0, 32, (10000, 32))
    lo, hi = np.percentile(data[ind].mean(axis=1), [2.5, 97.5], axis=0)
    for i, fields in enumerate((("delta", "low", "high"), ("equal_length_delta", "equal_low", "equal_high"))):
        for x, label in zip((data[:, i].mean(), lo[i], hi[i]), fields):
            equal(x, row[label])
    if row["comparator"] == "svip-plus":
        results[row["group"]] = data.mean(axis=0).round(3).tolist()

per_request, per_arm = defaultdict(Counter), defaultdict(Counter)
for row in records("repeat_by_prompt"):
    obs = {k: int(row[k]) for k in ("N", "R", "K", "L", "ns")}
    per_request[row["key"], row["arm"], row["rep"]].update(obs)
    per_arm[row["group"], row["arm"], row["repeat128"]].update(obs)
assert len(per_request) == 256
for key, obs in per_request.items():
    t = cases[key]
    for col in ("N", "K", "L"):
        equal(obs[col], t[col])
    equal(obs["R"], t["rounds"])
    equal(obs["ns"] / 1e9, t["clock"])
for row in records("repeat_by_arm"):
    item = per_arm[row["group"], row["arm"], row["repeat128"]]
    for col in item:
        equal(item[col], row[col])
    equal(item["N"] / item["R"], row["per_round"])
    total = sum(per_arm[row["group"], row["arm"], v]["N"] for v in ("0", "1"))
    equal(item["N"] * 100 / total, row["share_pct"])
short = records("rep2_contrast")
long = records("rep3_cases")
assert len(short) == 10 and len(long) == 4
for row in long:
    for key, col in (("lean11", "c9"), ("svip-plus", "s1")):
        item = cases[row["key"], key, "0"]
        assert item["input"] == row["input_hash"]
        equal(100 * float(item["dup4"]), row["old_" + col + "_repeat"])
        equal(item["length"], row["old_" + col + "_len"])
    assert (row["new_c9_hash"] == row["new_s1_hash"]) == (row["new_equal"] == "True")
for name in ("rep1_forks", "rep2_forks"):
    for row in records(name):
        if row["kind"] in ("replay", "rejected-tail"):
            equal(row["max_abs"], 0)
            assert all(row[key] == "True" for key in row if key.endswith("_equal"))
mm = json.loads((root / "rep_mm1/comparison.json").read_text())
results["projection_difference_counts"] = [r["w4_vs_w3"]["ne"] for r in mm["rows"]]
results["paired_conflicts"] = counts["all", "both", "across", "diff"]
results["matching_short"] = sum(int(r["same_through_end"]) for r in short)
results["matching_long"] = sum(r["new_equal"] == "True" for r in long)
print(json.dumps(dict(status="PASS", **results)))
