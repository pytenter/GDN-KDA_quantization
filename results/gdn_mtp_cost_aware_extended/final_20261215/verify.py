"""Check the redacted export, paired ratios and shared control using Python 3.10+."""
import csv
import gzip
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if not __debug__:
    raise RuntimeError("Assertions are required. Remove -O.")


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(ROOT / path, "rt", newline="", encoding="utf-8-sig") as f:
        yield from csv.DictReader(f)


def eq(x, y):
    assert math.isclose(float(x), float(y), rel_tol=1e-9, abs_tol=1e-10), (x, y)


def total(records, field):
    return sum(float(r[field]) for r in records)


def rate(records):
    return total(records, "decode_tokens") / total(records, "decode_seconds")


def check_summary(s, data):
    assert len(data) == int(s["requests"]) == int(s["valid_decode"])
    assert int(s["prompts"]) * 3 == len(data)
    assert all(v == 3 for v in Counter(x["key"] for x in data).values())
    eq(rate(data), s["tok_s"])
    eq(total(data, "output_tokens") / total(data, "seconds"), s["e2e_tps"])
    assert sum(r["finish"] == "stop" for r in data) == int(s["eos"])
    if s["method"] != "ar":
        rounds = total(data, "rounds")
        eq(rounds, s["rounds"])
        for key, num in [("committed", "round_tokens"), ("accepted", "accepted"),
                         ("mean_k", "proposed"), ("decisions", "decisions")]:
            eq(total(data, num) / rounds, s[key])
        eq(1000 * total(data, "round_wall_s") / rounds, s["round_ms"])


def paired(s, a, b):
    assert a.keys() == b.keys()
    common = []
    for i in sorted(a):
        x, y = a[i], b[i]
        assert x["input_sha256"] == y["input_sha256"] and x.get("gpu_index") == y.get("gpu_index")
        if s["scope"].startswith("same-output") and x["output_sha256"] != y["output_sha256"]:
            continue
        if s["scope"] == "same-output-and-depth" and x["round_shape_sha256"] != y["round_shape_sha256"]:
            continue
        common.append(i)
    assert len(common) == int(s["pairs"]), s
    if common:
        eq(rate([a[i] for i in common]) / rate([b[i] for i in common]), s["total_ratio"])
    else:
        assert not s["total_ratio"]
    return common


def panel(prefix, expected):
    data = defaultdict(dict)
    for r in rows(prefix + "requests.csv"):
        group = data[r["group"], r["panel"], r["method"]]
        key = r["key"], int(r["repeat"])
        assert key not in group and key[1] in range(3)
        assert r["finish"] in {"length", "stop"} and int(r["output_tokens"]) <= 4096
        assert r["finish"] != "length" or int(r["output_tokens"]) == 4096
        assert int(r["output_tokens"]) - int(r["first_tokens"]) == int(r["decode_tokens"]) > 0
        eq(float(r["seconds"]) - float(r["ttft"]), r["decode_seconds"])
        eq(rate([r]), r["decode_tok_s"])
        for field in ("input_sha256", "output_sha256", "receipt_sha256"):
            assert len(bytes.fromhex(r[field])) == 32
        group[key] = r
    assert sum(map(len, data.values())) == expected
    checked = set()
    for s in rows(prefix + "summary.csv"):
        key = s["group"], s["panel"], s["method"]
        assert key in data and key not in checked
        check_summary(s, list(data[key].values()))
        checked.add(key)
    assert checked == data.keys()
    matched = set()
    for s in rows(prefix + "statistics.csv"):
        key = s["group"], s["panel"]
        ix = paired(s, data[key + (s["candidate"],)], data[key + (s["reference"],)])
        if s["scope"] == "all":
            matched.update((key, s["candidate"], s["reference"], i) for i in ix)
    for r in rows(prefix + "pairs.csv.gz"):
        group, i = (r["group"], r["panel"]), (r["key"], int(r["repeat"]))
        matched.remove((group, r["candidate"], r["reference"], i))
        a, b = [data[group + (r[k],)][i] for k in ("candidate", "reference")]
        eq(float(a["decode_tok_s"]) / float(b["decode_tok_s"]), r["ratio"])
        assert (a["output_sha256"] == b["output_sha256"]) == (r["same"] == "True") == (not r["fork"])
    assert not matched
    return data


def verify():
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        h, name = line.split("  ", 1)
        assert digest(ROOT / name) == h, name
    assert digest(ROOT / "prior/inventory.json") == read("prior/closed.json")["inventory"]
    old = panel("prior/table1-", 5376)
    assert len({r["receipt_sha256"] for group in old.values() for r in group.values()}) == 5376
    snapshot = list(rows("../prior/timing.csv"))
    assert len(snapshot) == 4544
    for r in snapshot:
        x = old[r["group"], r["panel"], r["method"]][r["key"], int(r["repeat"])]
        assert all(r[k] == x[k] for k in ("input_sha256", "output_sha256", "receipt_sha256",
                                          "prompt_id", "seconds", "decode_tokens"))
    meta = read("manifest.json")
    sched = meta["schedule"]
    assert len(read("qualification-comparison.json")["records"]) == 63
    prompts = {p["key"]: p for p in rows("../planned/held-out-inputs.csv")}
    assert len(prompts) == len({p["prompt_id"] for p in prompts.values()}) == 128
    controls, unique, horizons = {}, {}, {}
    device_groups = defaultdict(list)
    for cap, count in ((7, 4608), (15, 5184)):
        fit = "fit/k" + str(cap) + "/"
        latency = read(fit + "latency-done.json")
        assert digest(ROOT / fit / "latency-models.csv") == latency["public_sha256"]
        assert sum(1 for _ in rows(fit + "latency-models.csv")) == latency["rows"]
        groups = panel(f"online/k{cap}/new-", count)
        for (g, p, m), cases in groups.items():
            assert p == "fresh" and len(cases) == 192
            if m in ("utility", "v2"):
                horizons[g, m + str(cap)] = cases
            for (k, rep), r in cases.items():
                ref = prompts[k]
                assert ref["group"] == g and ref["prompt_id"] == r["prompt_id"]
                assert (ref["input_sha256"], ref["prompt_tokens"]) == (r["input_sha256"], r["input_tokens"])
                part = sched["parts"][r["archive"]]
                assert k in part["keys"] and part["rep"] == rep and m in part["methods"][g]
                assert part["gpu"] == r["gpu_index"]
                assert controls.setdefault((k, rep), part["gpu"]) == part["gpu"]
                assert part["cap"] == (7 if m == "ar" else cap)
                ident = (k, rep, m, 0 if m == "ar" else cap)
                if ident in unique:
                    assert m == "ar" and r == unique[ident]
                    continue
                unique[ident] = r
                device_groups[part["gpu"], g, str(ident[-1]), m].append(r)
    assert len(controls) == 384 and len(unique) == 9408
    assert len({r["receipt_sha256"] for r in unique.values()}) == 9408
    assert sum(bool(r["rounds_sha256"]) for r in unique.values()) == 9024
    assert Counter(r["gpu_index"] for r in unique.values()) == sched["counts"]
    assert Counter(r["archive"] for r in unique.values()) == {
        n: s["requests"] for n, s in sched["parts"].items()}
    for s in rows("online/device-summary.csv"):
        items = device_groups.pop((s["device"], s["group"], s["cap"], s["method"]))
        eq(rate(items), s["tok_s"])
        assert len(items) == int(s["requests"])
    assert not device_groups
    for stage in meta["stages"].values():
        assert stage["passed"] and stage["exit"] == 0 and stage["natural_stop"]
        if stage["suite"] != "ar":
            graphs = stage["graphs"]
            assert graphs["target_split_count"] == graphs["draft_extend_split_count"] == 32
            assert graphs["target_widths"] == graphs["draft_extend_widths"] == list(range(4, stage["kmax"] + 2))
            assert graphs["ring"] == stage["ring"] == 2 * (stage["kmax"] + 1)
    for s in rows("online/horizon.csv"):
        paired(s, horizons[s["group"], s["candidate"]], horizons[s["group"], s["ref"]])
    print("V1 5376 (4544 retained), dual 9408 (384 shared AR), requests and pairs verified")
    for s in rows("depth-paired.csv"):
        a, b = [horizons[s["group"], k] for k in ("v27", "v215")]
        assert len(a) == len(b) == int(s["pairs"]) == 192
        assert sum(float(b[i]["decode_tok_s"]) > float(a[i]["decode_tok_s"]) for i in a) == int(s["wins15"])
        assert sum(a[i]["output_sha256"] == b[i]["output_sha256"] for i in a) == int(s["identical"])
        t7, t15 = rate(a.values()), rate(b.values())
        eq(t7, s["tps7"])
        eq(t15, s["tps15"])
        eq(100 * (t15 / t7 - 1), s["change_pct"])
        for key, cost in [("commit_gain_pct", "round_tokens"), ("round_cost_pct", "round_wall_s")]:
            x, y = [total(z.values(), cost) / total(z.values(), "rounds") for z in (a, b)]
            eq(100 * (y / x - 1), s[key])
        print(f"{s['group']} V2 {t7:.3f} -> {t15:.3f} tok/s, {100*(t15/t7-1):+.3f}%")


if __name__ == "__main__":
    verify()
