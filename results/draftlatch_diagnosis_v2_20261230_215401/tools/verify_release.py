"""Second calculation from request and round records. CPU only, standard library."""
import csv
import gzip
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
WEIGHT = {"MT": 2, "GSM": 2, "HE": 2, "8K": 1, "32K": 1}
if not __debug__:
    raise SystemExit("Run Python without -O")


def rows(name):
    file = BASE / name
    with (gzip.open(file, "rt") if name.endswith(".gz") else file.open()) as f:
        yield from csv.DictReader(f)


def close(a, b):
    assert math.isclose(float(a), float(b), abs_tol=1e-7, rel_tol=1e-10), (a, b)


def key(r):
    return r["model"], r["id"], r["arm"], r["rep"]


def manifest(root):
    names = set()
    for line in (root / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        path = root / name
        assert name not in names and path.resolve().is_relative_to(root) and not path.is_symlink()
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, name
        names.add(name)
    return names


def main():
    recorded = manifest(BASE)
    assert {p.relative_to(BASE).as_posix() for p in (BASE / "raw").iterdir() if p.is_file()} == {
        "raw/" + x for x in manifest(BASE / "raw") | {"SHA256SUMS"}
    }
    published = json.loads((BASE / "PUBLICATION.json").read_text())
    assert set(published["public_edits"]) <= recorded
    assert len(published["public_edits"]) + published["unchanged_entries"] == 121
    panel = list(rows("panel.csv"))
    assert len(panel) == 12 and len({p["unit"] for p in panel}) == 10
    expected = {(m, str(i), a, str(r)) for m in ("9B", "4B")
                for i, p in enumerate(panel, 1) for r in range(4)
                for a in ("AR", "A", "SVIP", "Step", "B", "C", "D")
                if a not in ("B", "C", "D") or p["rep4way"] == "1"}
    req = list(rows("raw/requests.csv"))
    q = {key(r): r for r in req}
    assert set(q) == expected and len(req) == len(q) == 504
    assert Counter(x["arm"] == "AR" for x in req) == {True: 96, False: 408}
    per_arm = defaultdict(list)
    for (m, i, a, rep), row in q.items():
        ar = q[m, i, "AR", rep]
        p = panel[int(i)-1]
        assert row["gpu"] == p["card_" + m] and row["task"] == p["dataset"]
        assert row["rep4way"] == p["rep4way"] and row["limit"] == p["cap"]
        assert row["ar_equal"] == "1" and float(row["decode_s"]) > 0
        assert all(row[x] == ar[x] for x in ("prompt_n", "stop", "out_n", "decode_n"))
        assert int(row["out_n"]) == int(row["decode_n"]) + 1
        if rep != "0":
            per_arm[m, a, row["task"]].append(row)
    assert sum(map(len, per_arm.values())) == 378
    print("504 unique observations, 96 AR + 408 SD, 378 timed + 126 instrumented.")
    print("Panel, bindings, lengths, stops and recorded AR equality flags match.")
    seq = defaultdict(list)
    for r in rows("raw/rounds.csv.gz"):
        trace = seq[key(r)]
        item = tuple(int(r[c]) for c in ("before", "after", "k", "width", "accepted", "decisions"))
        first, last, k, width, accepted, _ = item
        assert int(r["index"]) == len(trace)
        assert first == (trace[-1][1] if trace else 1) and 0 < last-first <= k+1
        assert 1 <= k <= 15 and 0 <= accepted <= k and width == k+1
        trace.append(item)
    assert set(seq) == {k for k in q if k[2] != "AR"}
    for (m, i, a, rep), trace in seq.items():
        row = q[m, i, a, rep]
        assert len(trace) == int(row["rounds"]) == int(row["verifies"])
        assert trace[-1][1] == int(row["out_n"])
        assert trace == seq[m, i, "A" if a in ("A", "B", "C", "D") else a, "0"]
    counts = Counter()
    for (m, i, a, rep), trace in seq.items():
        counts[m, rep == "0"] += len(trace)
    assert counts == {("9B", False): 34377, ("9B", True): 11459,
                      ("4B", False): 27312, ("4B", True): 9104}
    print("82,252 emitting rounds (61,689 timed + 20,563 instrumented), matched A-D decisions.")
    macro = {(r["model"], r["arm"]): r for r in rows("stats/new_macro.csv")
             if r["rep"] == "pool" and r["panel"] == "base"}
    costs = {(r["model"], r["diff"]): r for r in rows("stats/weighted_cost.csv") if r["rep"] == "pool"}
    for m in ("9B", "4B"):
        rate = {}
        for a in ("AR", "A", "SVIP", "Step"):
            weighted = 1.
            for t, power in WEIGHT.items():
                data = per_arm[m, a, t]
                tps = sum(int(v["decode_n"]) for v in data) / math.fsum(float(v["decode_s"]) for v in data)
                weighted *= tps**power
            rate[a] = weighted**(1/8)
            close(rate[a], macro[m, a]["tps_geo"])
        print(m, "tok/s", " ".join(f"{a}={v:.3f}" for a, v in rate.items()))
        for a in ("SVIP", "Step"):
            gain = 100 * (rate["A"]/rate[a]-1)
            close(gain, macro[m, a]["A_vs_arm_pct"])
            print(f"  A/{a} {gain:+.3f}%")
        for name in ("B-A", "C-A", "D-B", "D-A", "D-C"):
            extra = 0.
            left, right = name.split("-")
            for t, power in WEIGHT.items():
                ref = [r for r in per_arm[m, "A", t] if r["rep4way"] == "1"]
                assert len(ref) == 3
                triggers = sum(k < 15 for r in ref for _, _, k, *_ in seq[key(r)])
                dt = math.fsum(float(q[m, r["id"], left, r["rep"]]["decode_s"]) -
                               float(q[m, r["id"], right, r["rep"]]["decode_s"]) for r in ref)
                extra += power / 8 * dt * 1e6 / triggers
            close(extra, costs[m, name]["us_event"])
            print(f"  {name} {extra:.3f} us/trigger")
    for folder, count, filename in [("components", 196, "components_us.csv"), ("ar_probe", 221, "ar_meta.csv")]:
        proof = json.loads((BASE / folder / "proof.json").read_text())
        assert proof["output_matches"] and proof["steps"] == count and proof["model"] == "4B"
        assert sum(1 for _ in rows(folder + "/" + filename)) == count
    comp = list(rows("components/components_us.csv"))
    assert len({r["round"] for r in comp}) == 45
    head = math.fsum(float(x["lm_head"]) for x in comp)
    share = 100*head/math.fsum(float(x["total"]) for x in comp)
    lm = next(x for x in rows("stats/component_mean.csv") if x["metric"] == "lm_head")
    close(head/196, lm["mean_us"])
    close(share, lm["share_pct"])
    print(f"2 independent 4B probes, LM head {head/196:.3f} us, {share:.3f}% of measured steps.")
    print("Independent release checks passed.")


if __name__ == "__main__":
    main()
