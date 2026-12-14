"""Recompute public rates and check protocol coverage with only Python 3.10+."""
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if not __debug__:
    raise RuntimeError("Run without -O to enable the checks")


def rows(path):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(ROOT / path, "rt", newline="", encoding="utf-8") as f:
        yield from csv.DictReader(f)


def eq(value, reported):
    assert math.isclose(value, float(reported), rel_tol=1e-9, abs_tol=1e-10), (value, reported)


def online():
    def ident(r):
        return r["group"], r["panel"], r["method"]

    def rate(samples):
        return sum(int(r["decode_tokens"]) for r in samples) / sum(
            float(r["decode_seconds"]) for r in samples
        )

    groups = defaultdict(dict)
    archives = Counter()
    for r in rows("prior/timing.csv"):
        bucket = groups[ident(r)]
        key = (r["key"], r["repeat"])
        assert key not in bucket and r["finish"] in ("stop", "length")
        assert int(r["output_tokens"]) - int(r["first_tokens"]) == int(r["decode_tokens"]) > 0
        eq(float(r["seconds"]) - float(r["ttft"]), r["decode_seconds"])
        bucket[key] = r
        archives[r["archive"]] += 1
    manifest = json.loads((ROOT / "manifest.json").read_text())
    stages = {k: v["complete"]["requests"] for k, v in manifest["stages"].items()
              if v["device"] == "primary" and v["exit"] == 0 and v["complete"]["passed"]}
    assert archives == stages and len(stages) == 11 and sum(archives.values()) == 4544
    overlap = set()
    for r in rows("../gdn_mtp_early_decision/timing.csv"):
        key = (r["key"], r["repeat"])
        now = groups[ident(r)][key]
        assert all(now[k] == r[k] for k in
                   ("receipt_sha256", "input_sha256", "output_sha256", "decode_tokens", "prompt_id"))
        overlap.add((ident(r), key))
    assert len(overlap) == 896
    summary = list(rows("prior/summary.csv"))
    assert len(summary) == len(groups) == 56
    for r in summary:
        subset = groups[ident(r)]
        repeats = 2 if r["panel"] == "confirmation" and r["method"] != "ar" else 3
        assert len(subset) == int(r["requests"]) == 32 * repeats
        assert len({x[0] for x in subset}) == 32
        eq(rate(subset.values()), r["tok_s"])
    pairs = 0
    for r in rows("prior/statistics.csv"):
        index = r["group"], r["panel"]
        a, b = [groups[index + (r[k],)] for k in ("candidate", "reference")]
        common = sorted(a.keys() & b.keys())
        assert all(a[i]["input_sha256"] == b[i]["input_sha256"] for i in common)
        if r["scope"] == "same-output":
            common = [i for i in common if a[i]["output_sha256"] == b[i]["output_sha256"]]
        else:
            assert r["scope"] == "all"
            pairs += len(common)
        assert len(common) == int(r["pairs"])
        if common:
            eq(rate([a[i] for i in common]) / rate([b[i] for i in common]), r["total_ratio"])
        else:
            assert not r["total_ratio"]
    assert pairs == sum(1 for _ in rows("prior/pairs.csv.gz")) == 20800
    return dict(requests=sum(archives.values()), overlap=len(overlap), matched_pairs=pairs)


def oracle(matrix, cap):
    # Every cell contains the sums of three trials. The common factor cancels.
    rho = 0.0
    for _ in range(60):
        chosen = [max(line[:cap], key=lambda z: z[0] - rho * z[1] * 1e-9) for line in matrix]
        update = 1e9 * sum(n for n, _ in chosen) / sum(t for _, t in chosen)
        if abs(update - rho) < 1e-10:
            return update
        rho = update
    raise ArithmeticError("No convergence")


def scan():
    samples = {(r["ring"], r["group"], r["key"], r["prefix"]): r["strict"] == "True"
               for r in rows("analysis/sample-distribution.csv")}
    assert Counter(i[0] for i in samples) == {"16": 2892, "32": 2892}
    assert Counter(i[0] for i in samples if samples[i]) == {"16": 2882, "32": 2852}
    totals = defaultdict(lambda: [0, 0, 0, 0])
    data = defaultdict(dict)
    seen = defaultdict(int)
    for r in rows("analysis/scan-timing.csv.gz"):
        index = ring, group, key, prefix = r["ring"], r["group"], r["key"], r["prefix"]
        k, n, ns = int(r["k"]), int(r["submitted"]), int(r["wall_ns"])
        assert int(r["graph_width"]) == k + 1 and 0 < n == int(r["accepted"]) + 1 <= k + 1
        assert 1 <= k <= int(ring) // 2 - 1 and ns > 0
        bit = 1 << ((k - 1) * 3 + int(r["repeat"]))
        assert 0 <= int(r["repeat"]) < 3 and not seen[index] & bit
        seen[index] |= bit
        for scope in (("all", "strict") if samples[index] else ("all",)):
            cell = totals[ring, group, scope, k]
            cell[0] += n
            cell[1] += int(r["reference_submitted"])
            cell[2] += ns
            cell[3] += 1
        if samples[index] and ring == "32":
            assert r["match"] == "1"
            line = data[group].setdefault((key, prefix), [[0, 0] for _ in range(15)])
            line[k-1][0] += n
            line[k-1][1] += ns
    assert samples.keys() == seen.keys()
    assert all(mask == (1 << (3 * (int(i[0]) // 2 - 1))) - 1 for i, mask in seen.items())
    for r in rows("analysis/3-all-vs-strict.csv"):
        n, ref, ns, count = totals[r["ring"], r["group"], r["scope"], int(r["k"])]
        assert (n, ref, count) == (int(r["submitted"]), int(r["uniform_ref"]), int(r["repeats"]))
        eq(ns * 1e-9, r["seconds"])
        eq(1e9 * n / ns, r["actual_tps"])
        eq(1e9 * ref / ns, r["reference_tps"])
    fixed = defaultdict(dict)
    for r in rows("analysis/3-fixed.csv"):
        g, k = r["group"], int(r["k"])
        n, _, ns, count = totals["32", g, "strict", k]
        assert count == 3 * int(r["prefixes"])
        eq(n * 1e9 / ns, r["tok_s"])
        fixed[g][k] = n * 1e9 / ns
    by_prompt = defaultdict(dict)
    for g, cases in data.items():
        for (key, prefix), line in cases.items():
            overall = by_prompt[g].setdefault(key, [[0, 0] for _ in range(15)])
            for i, (n, ns) in enumerate(line):
                overall[i][0] += n
                overall[i][1] += ns
    for r in rows("analysis/5-oracle.csv"):
        g, cap = r["group"], int(r["Kmax"])
        k = max(range(1, cap + 1), key=fixed[g].get)
        assert k == int(r["best_k"]) and len(data[g]) == int(r["N"])
        eq(fixed[g][k], r["fixed"])
        eq(oracle(data[g].values(), cap), r["round_oracle"])
        eq(oracle(by_prompt[g].values(), cap), r["prompt_oracle"])
    detail = sum(1 for _ in rows("analysis/detail-timing.csv.gz"))
    count = sum(cell[-1] for i, cell in totals.items() if i[2] == "all")
    assert detail == 7920 and count == 190872
    return dict(timed=count, diagnostics=detail,
                best_fixed={g: max(d, key=d.get) for g, d in fixed.items()})


def cross():
    refs = {(r["group"], r["source"], r["key"], r["prefix"]): r
            for r in rows("cross-analysis/prefixes.csv")}
    assert len(refs) == 512
    seen = set()
    grouped = defaultdict(lambda: [0, 0, 0])
    for r in rows("cross-analysis/timing.csv.gz"):
        key = r["group"], r["source"], r["key"], r["prefix"]
        idx = key, r["method"], r["repeat"]
        assert idx not in seen
        seen.add(idx)
        ref = refs[key]
        assert all(ref[f] == "True" for f in ("previous_same", "same_output", "stable"))
        scopes = ["all", "original-stable"]
        if r["same_as_utility"] == "True":
            scopes.append("same-as-utility")
        for scope in scopes:
            entry = grouped[r["group"], r["source"], scope, r["method"]]
            entry[0] += int(r["submitted"])
            entry[1] += int(r["wall_ns"])
            entry[2] += 1
    assert len(seen) == 512 * 13 * 3
    for r in rows("cross-analysis/matrix.csv"):
        n, ns, count = grouped.pop((r["group"], r["source"], r["scope"], r["method"]))
        assert count == 3 * int(r["n"])
        eq(n * 1e9 / ns, r["tok_s"])
        eq(n / count, r["commits"])
        eq(ns / count / 1e6, r["ms"])
    assert not grouped
    return dict(prefixes=len(refs), trials=len(seen))


if __name__ == "__main__":
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        digest, file = line.split("  ", 1)
        assert hashlib.sha256((ROOT / file).read_bytes()).hexdigest() == digest, file
    for item in rows("v1/7-8-ablation.csv"):
        eq(float(item["tokens"]) / float(item["seconds"]), item["tok_s"])
    print(json.dumps(dict(online=online(), scan=scan(), cross=cross()), indent=2))
