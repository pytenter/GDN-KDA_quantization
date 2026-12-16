"""Recompute Utility-v3 final online tables using only the published rows and NumPy."""
import argparse
import csv
import hashlib
import io
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[4]
DATA = ROOT / "results/gdn_mtp_utility_v3/final_20261216"
PREVIOUS = DATA.parent / "progress_20261216"
BASE = ROOT / "deployment_variants/20261215"
if not __debug__:
    raise RuntimeError("Verification requires Python without -O")

sys.path.insert(0, str(BASE))
from assemble import digest, sources

# Use the frozen experiment code for aggregation and prompt-level inference.
with TemporaryDirectory() as tmp:
    for name, path in sources("v3"):
        if name in ("stat3.py", "prepare.py", "plan.py", "audit3.py"):
            (Path(tmp) / name).write_bytes(path.read_bytes())
    sys.path.insert(0, tmp)
    from stat3 import by, compare, pooled, summary
    sys.path.pop(0)
sys.path.pop(0)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def table(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def check_equal(a, b):
    if a in (None, ""):
        return b in (None, "")
    if str(a) == str(b):
        return True
    try:
        return math.isclose(float(a), float(b), rel_tol=1e-10, abs_tol=1e-9)
    except (ValueError, TypeError):
        return False


def check_sources(manifest):
    for name, h in read(DATA / "report/integrity.json").items():
        assert digest(DATA / "report" / name) == h, name
    assert digest(BASE / "gdn_mtp_utility_v3/sources.json") == manifest["sources_sha256"]
    # Original CSV used CRLF. requests.csv now includes two additional hashes.
    for name, h in manifest["source_csv_sha256"].items():
        buf = io.StringIO(newline="")
        records = table(DATA / name)
        fields = [c for c in records[0] if c not in ("receipt_sha256", "rounds_sha256")]
        writer = csv.DictWriter(buf, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
        assert hashlib.sha256(buf.getvalue().encode()).hexdigest() == h, name


def load_records(manifest):
    completion = read(DATA / "completion.json")
    runs = {v["tag"]: v for v in manifest["runs"]}
    assert len(runs) == 24 and manifest["controller"] == completion["controller"]
    assert {k: r["verified_sha256"] for k, r in runs.items()} == completion["sha"]
    prompts = read(DATA / "prompts.json")
    assert prompts == read(PREVIOUS / "prompts.json")
    assert len(prompts) == len({x["sha"] for x in prompts.values()}) == 192
    for run in runs.values():
        assert run["controller"] == completion["controller"]
        assert run["gpu"] == "NVIDIA GeForce RTX 4090" and run["seed"] == 1
        assert run["natural_stop"] and run["cap"] == 4096 and run["ring"] == 32
        assert run["state"] == "FP32" and run["kv"] == "BF16" and run["layers"] == 24
        if run["suite"] != "ar":
            assert run["target_split_count"] == run["draft_extend_split_count"] == 32
            assert run["target_widths"] == run["draft_extend_widths"] == list(range(2, 17))
            assert run["real_and_graph_batch"] == 1
    rows = table(DATA / "requests.csv")
    assert len(rows) == completion["valid"] == manifest["planned"] == 8064
    assert Counter(r["source"] for r in rows) == manifest["record_counts"]
    assert len({r["receipt_sha256"] for r in rows}) == len(rows)
    index = {}
    text_fields = {"group", "key", "method", "category", "rid", "source", "finish"}
    floats = {"decode_seconds", "seconds", "ttft", "tok_s"}
    for r in rows:
        for k, value in r.items():
            if k not in text_fields and not k.endswith("sha256"):
                r[k] = (float if k in floats else int)(value) if value else None
        key, m, rep = r["key"], r["method"], r["repeat"]
        msg, run = prompts[key], runs[r["source"]]
        assert (key, m, rep) not in index and rep in range(3)
        assert r["device"] == run["device"] and msg["group"] == r["group"]
        panel = "core" if msg["idx"] < 80 else "extend"
        assert run["schedule"] == f"{panel}-r{rep}-g{r['device']}"
        assert run["suite"] == ("ar" if m == "ar" else "online")
        assert r["input_tokens"] == msg["length"] and r["input_sha256"] == msg["sha"]
        assert r["category"] == msg["category"] and r["finish"] in ("stop", "length")
        assert r["eos"] == int(r["finish"] == "stop")
        assert 1 == r["first_tokens"] < r["output_tokens"] <= 4096
        assert r["finish"] != "length" or r["output_tokens"] == 4096
        assert r["decode_tokens"] == r["output_tokens"] - r["first_tokens"]
        assert r["decode_seconds"] > 0 and abs(r["seconds"] - r["ttft"] - r["decode_seconds"]) < 1e-5
        for field in ("output_sha256", "receipt_sha256"):
            assert re.fullmatch("[a-f0-9]{64}", r[field])
        if m != "ar":
            assert re.fullmatch("[a-f0-9]{64}", r["rounds_sha256"])
            assert 0 < r["rounds"] <= r["proposed"] <= 15 * r["rounds"]
            assert 0 <= r["accepted"] <= r["proposed"]
            assert r["raw_committed"] == r["decode_tokens"]
        index[key, m, rep] = r
    old = table(PREVIOUS / "requests.csv")
    assert len(old) == manifest["previously_published"] == 7168
    for a in old:
        b = index[a["key"], a["method"], int(a["repeat"])]
        assert a["stop"] == b["finish"]
        for k in a.keys() & b.keys():
            if b["method"] == "ar" and k in ("proposed", "accepted", "checks", "rounds"):
                assert b[k] is None and a[k] == "0"
            else:
                assert check_equal(a[k], b[k]), (b["rid"], k)
    assert len(index) - len(old) == manifest["new_records"] == 896
    print("8,064 requests, including 896 new extension records. All prior rows match.")
    return index, prompts


def extra_stats(group, a, b, results):
    for rep in range(3):
        for series in (a, b):
            sample = [r for r in series if r["repeat"] == rep]
            results["repeats"].append(dict(group=group, repeat=rep, method=series[0]["method"],
                                           prompts=len(sample), tps=pooled(sample)))
    subsets = {
        "all": lambda x, y: True,
        "same": lambda x, y: x["output_sha256"] == y["output_sha256"],
        "both_stop": lambda x, y: x["finish"] == y["finish"] == "stop",
        "either_capped": lambda x, y: "length" in (x["finish"], y["finish"]),
    }
    for subset, select in subsets.items():
        v, f = zip(*[(x, y) for x, y in zip(a, b) if select(x, y)])
        z = dict(group=group, subset=subset, prompts=len({x["key"] for x in v}),
                 pairs=len(v), delta_pct=100 * (pooled(v) / pooled(f) - 1))
        for prefix, data in (("v3", v), ("forced", f)):
            rounds = sum(x["rounds"] for x in data)
            z[prefix + "_tok_s"] = pooled(data)
            z[prefix + "_wall_ms"] = 1000 * sum(x["decode_seconds"] for x in data) / rounds
            z[prefix + "_commit"] = sum(x["decode_tokens"] for x in data) / rounds
            z[prefix + "_checks"] = sum(x["checks"] for x in data) / rounds
        results["stop_groups"].append(z)


def calculate(manifest, index, prompts):
    results, family = defaultdict(list), []
    forks = {(r["group"], r["method"], r["key"], int(r["repeat"])): r
             for r in table(DATA / "divergences.csv")}
    assert len(forks) == 7488
    for group, methods in manifest["methods"].items():
        keys = sorted(k for k, v in prompts.items() if v["group"] == group)
        assert len(keys) == 96
        names = manifest["aliases"][group]
        primary = {"dloop-full", "svip-opt", "v2", names["period"], names["static"], names["forced"]}
        for k in keys:
            assert len({index[k, "ar", j]["device"] for j in range(3)}) == 2
        a = [index[k, "v3", j] for k in keys for j in range(3)]
        for method in methods:
            b = [index[k, method, j] for k in keys for j in range(3)]
            results["performance"].append(dict(group=group, method=method, **summary(b)))
            for dim in ("repeat", "device", "category"):
                for (label,), part in by(b, dim).items():
                    results["strata"].append(dict(group=group, method=method, dimension=dim,
                                                  stratum=str(label), **summary(part)))
            if method == "v3":
                continue
            subsets = defaultdict(list)
            for x, y in zip(a, b):
                assert all(x[k] == y[k] for k in ("key", "device", "repeat", "input_sha256"))
                same = x["output_sha256"] == y["output_sha256"]
                fork = forks.pop((group, method, x["key"], x["repeat"]))
                assert int(fork["same"]) == same and int(fork["device"]) == x["device"]
                assert int(fork["v3_length"]) == x["output_tokens"]
                assert int(fork["other_length"]) == y["output_tokens"]
                if same:
                    assert not fork["first_difference"]
                    subsets["same"].append((x, y))
                else:
                    assert 1 <= int(fork["first_difference"]) <= min(x["output_tokens"], y["output_tokens"]) + 1
                subsets["all"].append((x, y))
                for dim in ("device", "repeat", "category"):
                    subsets[f"{dim}-{x[dim]}"].append((x, y))
            for label, sample in subsets.items():
                u, v = zip(*sample)
                seed = int(hashlib.sha256((group + label).encode()).hexdigest()[:8], 16)
                same = sum(x["output_sha256"] == y["output_sha256"] for x, y in sample)
                c = dict(group=group, method=method, subset=label, identical=same, **compare(u, v, seed))
                results["paired"].append(c)
                if label == "all" and method in primary:
                    family.append(c)
            if method == "forced":
                extra_stats(group, a, b, results)
                print(f"{group}: V3 {pooled(a):.3f}, forced {pooled(b):.3f} tok/s")
    assert not forks and len(family) == 11
    prev = 0
    for i, item in enumerate(sorted(family, key=lambda x: x["p"])):
        item["holm"] = prev = max(prev, min(1.0, (len(family) - i) * item["p"]))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Write new CSVs in an unused directory")
    args = parser.parse_args()
    manifest = read(DATA / "manifest.json")
    check_sources(manifest)
    index, prompts = load_records(manifest)
    results = calculate(manifest, index, prompts)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
    for name, rows in results.items():
        expected = table(DATA / (name + ".csv"))
        assert len(rows) == len(expected)
        if name == "paired":
            def ident(x):
                return x["group"], x["method"], x["subset"]
            by_id = {ident(x): x for x in rows}
            rows = [by_id[ident(x)] for x in expected]
        for i, (a, b) in enumerate(zip(rows, expected)):
            assert a.keys() == b.keys()
            for k in b:
                assert check_equal(a[k], b[k]), (name, i, k, a[k], b[k])
        if args.out:
            with (args.out / (name + ".csv")).open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=expected[0].keys(), lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
        print(name, len(rows), "rows OK")


if __name__ == "__main__":
    main()
