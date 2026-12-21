"""Read-only preflight. From repository root, redirect stdout to a new CSV."""
import csv, sys, math
from pathlib import Path

if not __debug__:
    raise RuntimeError("Run Python without -O")
p = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results/kda_mtp_p26_p27_20261219_1012")
def read(name):
    with (p / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))
def ident(r):
    return r["key"], int(r["anchor"]), r["prefix_sha"]
inputs = {r["key"]:r for r in read("inputs.csv")}
rows = [r for r in read("anchor_map.csv") if r["oct"] == r["strict"] == "1"]
anchors = {ident(r):r for r in rows}
assert len(inputs) == 32 and len(rows) == len(anchors) == 246
assert len({i[:2] for i in anchors}) == 246
assert len({i[2] for i in anchors}) == 246
assert set(inputs) - {i[0] for i in anchors} == {"v3-speed32-096"}
for (key, a, sha), r in anchors.items():
    assert int(r["context"]) == int(inputs[key]["ling_tokens"]) + a - 1
    assert r["aligned"] == "1" and r["clipped"] == "0" and int(r["remaining"]) > 16
    assert len(sha) == 64
labels = {}
for r in read("labels.csv"):
    i = ident(r)
    if i not in anchors:
        continue
    k = int(r["k"])
    assert (i,k) not in labels and r["chain_same"] == "1"
    labels[i,k] = int(r["L"])
    assert int(r["N"]) == labels[i,k] + 1
assert len(labels) == 246*15
t5 = {(r["length"],int(r["k"])):r for r in read("T5_cost.csv") if r["anchors"]=="oct"}
for band, n, nq in (("8K",127,16), ("32K",119,15)):
    ids = [i for i,r in anchors.items() if r["cell"].split("-")[0] == band]
    assert len(ids) == n and len({i[0] for i in ids}) == nq
    for k in range(1,16):
        v = [labels[i,k] for i in ids]
        assert all(0 <= labels[i,k] == min(k,labels[i,15]) for i in ids)
        assert math.isclose(sum(v)/n, float(t5[band,k]["L"]), abs_tol=1e-10)
        assert math.isclose(v.count(k)/n, float(t5[band,k]["accepted_all"]), abs_tol=1e-10)
    print(f"{band}: n={n}, questions={nq}, Base L15={sum(v)/n:.6f}", file=sys.stderr)
out = csv.writer(sys.stdout, lineterminator="\n")
out.writerow(["key","anchor","prefix_sha","cell","context"])
for i in sorted(anchors):
    out.writerow([*i,anchors[i]["cell"],anchors[i]["context"]])
