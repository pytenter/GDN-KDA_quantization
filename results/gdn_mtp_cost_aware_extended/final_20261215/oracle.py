"""Verify the offline upper bound from the public strict ring-32 timing rows."""
from collections import defaultdict
from verify import eq, rows


def solve(lines):
    rho = 0.
    for _ in range(60):
        winners = [max(line, key=lambda z: z[0] - rho * z[1] * 1e-9) for line in lines]
        rate = 1e9 * sum(x[0] for x in winners) / sum(x[1] for x in winners)
        if abs(rate - rho) < 1e-10:
            return rate, winners
        rho = rate
    raise ArithmeticError("Fractional optimization did not converge")


def check():
    def key(r):
        return r["group"], r["key"], r["prefix"]

    strict = {key(r) for r in rows("../analysis/sample-distribution.csv")
              if r["ring"] == "32" and r["strict"] == "True"}
    data = defaultdict(lambda: defaultdict(dict))
    for r in rows("../analysis/scan-timing.csv.gz"):
        if r["ring"] != "32" or key(r) not in strict:
            continue
        values = data[key(r)][int(r["k"])]
        rep = int(r["repeat"])
        assert rep not in values and r["submitted"] == r["reference_submitted"]
        values[rep] = int(r["submitted"]), int(r["wall_ns"])
    assert set(data) == strict and len(strict) == 2852
    matrix = defaultdict(list)
    for (group, _, _), trial in data.items():
        assert set(trial) == set(range(1, 16))
        line = []
        for k in range(1, 16):
            assert set(trial[k]) == {0, 1, 2}
            n, ns = zip(*trial[k].values())
            assert len(set(n)) == 1
            line.append((sum(n), sum(ns), k))
        matrix[group].append(line)
    for row in rows("oracle.csv"):
        lo, hi = int(row["min_k"]), int(row["max_k"])
        lines = [line[lo - 1:hi] for line in matrix[row["group"]]]
        assert len(lines) == int(row["prefixes"])
        rate, winners = solve(lines)
        eq(rate, row["oracle"])
        eq(max(1e9 * sum(t[0] for t in col) / sum(t[1] for t in col)
               for col in zip(*lines)), row["fix"])
        eq(sum(t[2] for t in winners) / len(winners), row["avg_k"])
        eq(100 * sum(t[2] > 7 for t in winners) / len(winners), row["deep_pct"])
        eq(sum(t[1] for t in winners) / (len(winners) * 3e6), row["ms"])
        print(f"{row['group']} k={lo}..{hi}: {rate:.3f} tok/s (offline)")


if __name__ == "__main__":
    check()
