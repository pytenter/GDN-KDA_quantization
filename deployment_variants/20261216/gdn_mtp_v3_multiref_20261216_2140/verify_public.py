"""Recompute the released multireference tables without a GPU or private inputs."""
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RESULTS = ROOT / "results" / HERE.name


def require(ok, *msg):
    if not ok:
        raise ValueError(msg)


def close(a, b):
    require(math.isclose(float(a), float(b), abs_tol=1e-9, rel_tol=1e-9), a, b)


def read(name):
    return json.loads((RESULTS / (name + ".json")).read_text(encoding="utf8"))


def table(name):
    path = RESULTS / (name + ".csv")
    f = path.open(encoding="utf8", newline="") if path.exists() else gzip.open(
        str(path) + ".gz", "rt", encoding="utf8", newline="")
    with f:
        return list(csv.DictReader(f))


def group(rows, *fields):
    out = defaultdict(list)
    for row in rows:
        out[tuple(row[k] for k in fields)].append(row)
    return out


def total(rows, field):
    return math.fsum(float(r[field]) for r in rows)


def integrity():
    for line in (HERE / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split("  ", 1)
        path = (ROOT / name).resolve()
        require(HERE in path.parents or RESULTS in path.parents, name)
        require(hashlib.sha256(path.read_bytes()).hexdigest() == expected, name)
    files = read("environment")["code"]
    source = json.loads((HERE / "source_map.json").read_text())
    for p in (HERE / "src").glob("*.py"):
        key = "src/" + p.name
        require(files[p.name] == source["original"][key], key)
        if key not in source["changes"]:
            require(files[p.name] == hashlib.sha256(p.read_bytes()).hexdigest(), key)
    ledger = table("receipt_index")
    status = read("phase_status")
    require(status["driver"] == "queue_complete", "unfinished")
    counts = Counter(r["job"] for r in ledger)
    require(counts == {k: v["n"] for k, v in status["jobs"].items()}, counts)
    require(len(counts) == 26 and len(ledger) == 1996, "ledger")
    require(len(group(ledger, "job", "key", "method", "repeat")) == len(ledger), "duplicate")
    require({r["job"] for r in ledger} == set(read("run_manifest")["jobs"]), "schedule")
    require(sum(r["count"] for r in read("on_off")) == 332, "comparison count")
    require(not any(r["mismatches"] for r in read("on_off")), "on/off")
    index = {(r["job"], r["key"], r["method"]): r for r in ledger}
    for name, mode in (("P3_receipts", "hi"), ("P3_AR", "ar"), ("P4_cases", "gp")):
        for row in table(name):
            stage = "gpar" if mode == "gp" and row["m"] == "ar" else mode
            key = (f"{stage}-{row['device']}-{row['rep']}", row["key"], row["m"])
            record = index[key]
            require((row["input_sha256"], row["h"], row["length"]) ==
                    (record["input_hash"], record["output_hash"], record["output_length"]), key)
    print("Verified 26 jobs and 1,996 receipts including qualification")


def natural(p):
    rows = table(p + "_receipts")
    require(len(rows) == len(group(rows, "group", "key", "m", "rep")), p)
    by = group(rows, "group", "m")
    for row in table(p + "_natural"):
        data = by[row["group"], row["m"]]
        close(len(data), row["samples"])
        close(total(data, "n"), row["N"])
        close(total(data, "t"), row["T"])
        close(total(data, "n") / total(data, "t"), row["tps"])
    prompts = group(table(p + "_prompts"), "group", "b")
    for row in table(p + "_pairs"):
        key = row["group"], row["b"]
        d = prompts[key]
        within = math.fsum((float(r["ra"]) - float(r["rb"])) *
                           (float(r["wa"]) + float(r["wb"])) / 2 for r in d)
        close(within, row["within"])
        close(within + float(row["wt"]), row["diff"])
        rates = []
        for method in ("lean", key[1]):
            data = by[key[0], method]
            rates.append(total(data, "n") / total(data, "t"))
        close(rates[0] / rates[1], row["ratio"])
    if p == "P3":
        ar = table("P3_AR")
        require(len(ar) == 64, "AR")
        for sample in by.values():
            pairs = group(sample, "key")
            require(len(pairs) == 32 and all(len(v) == 2 and {r["device"] for r in v} == {"0", "1"}
                                            for v in pairs.values()), "device pairing")
        labels = read("methods")["by_group"]
        for r in rows + ar:
            r["label"] = "AR" if r["m"] == "ar" else labels[r["group"]][r["m"]]["name"]
        for name, keys in (("all_natural_summary", ("group", "label")),
                           ("per_gpu_natural", ("group", "label", "device"))):
            groups = group(rows + ar, *keys)
            summary = table(name)
            require(len(summary) == len(groups), name)
            for r in summary:
                key = (r.get("group", r.get("band")), r["method"])
                data = groups[key if len(keys) == 2 else key + (r["device"],)]
                close(r["requests"], len(data))
                close(total(data, "n") / total(data, "t"), r.get("tps", r.get("decode_tps")))
    return len(rows)


def branches(p, methods, repeats):
    rows = table(p + "_raw")
    blocks = group(rows, "group", "source", "key", "generated")
    require(len(blocks) == sum(r["why"] == "ok" for r in table(p + "_coverage")), p)
    for key, block in blocks.items():
        require(len(block) == len(group(block, "m", "rep")) == methods * repeats, key)
        require(len(group(block, "prefix", "state", "common")) == 1, key)
        require(all(int(r["width"]) == 1 + int(r["k"]) for r in block), key)
    by = group(rows, "group", "m")
    speeds = {}
    for row in table(p + "_matrix"):
        g, src, m = row["group"], row["source"], row["m"]
        data = [r for r in by[g, m] if src == "all" or src == r["source"]]
        shared = group((r for r in data if r["common"] == "True"), "key")
        # Equal weight per prompt after averaging all its matched positions and repeats.
        n, t = (math.fsum(total(q, field) / len(q) for q in shared.values()) for field in ("n", "t"))
        close(n, row["weighted_n"])
        close(t, row["weighted_seconds"])
        close(n / t, row["tps"])
        close(total(data, "n") / total(data, "t"), row["raw_tps"])
        speeds[g, src, m] = n / t
    for r in table(p + "_pairs_fork"):
        a, b = (speeds[r["group"], r["source"], r[k]] for k in ("a", "b"))
        close(a / b, r["ratio"])
        close(a - b, r["diff"])
    for (g, a, b), sub in group(table(p + "_diagonal"), "group", "a", "b").items():
        parts = {r["part"]: float(r["tps"]) for r in sub}
        close(parts["controller"] + parts["trajectory"], speeds[g, a, a] - speeds[g, b, b])
    return len(rows)


def budgets():
    rows = table("P2_budget")
    for key, q in group(rows, "key", "source", "rep", "m", "scope").items():
        require(len(q) == len(group(q, "mode")) == 5 and len({r["K"] for r in q}) == 1, key)
    fields = ("group", "m", "scope", "mode")
    by = group(rows, *fields)
    for r in table("P2_allocation"):
        data = by[tuple(r[k] for k in fields)]
        close(total(data, "K"), r["drafts"])
        close(total(data, "n") / total(data, "t"), r["tps"])
    return len(rows)


def quality():
    rows = table("P4_cases")
    require(len(rows) == len(group(rows, "key", "m")) == 192, "quality")
    for sample in group(rows, "key").values():
        require(len(sample) == 6 and len(group(sample, "input_sha256", "device")) == 1, "GPQA pairing")
    for r in table("P4_quality"):
        data = [q for q in rows if q["m"] == r["m"]]
        close(len(data), 32)
        close(total(data, "correct"), r["correct"])
        close(total(data, "invalid"), r["invalid"])
        close(sum(q["finish"] == "length" for q in data), r["limit"])
    return len(rows)


if __name__ == "__main__":
    integrity()
    sizes = dict(old=natural("P0"), primary=branches("P1", 27, 3), allocation=budgets(),
                 hi=natural("P3"), pilot_branches=branches("P3", 9, 2), gpqa=quality())
    require(sizes == read("recheck"), sizes)
    print(json.dumps(sizes, sort_keys=True))
    print("PASS — published aggregates and paired point estimates")
