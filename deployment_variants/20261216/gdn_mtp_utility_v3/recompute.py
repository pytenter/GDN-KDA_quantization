"""Rebuild the 16 December V3 tables from public rows, with no server or GPU."""
import argparse
import csv
import hashlib
import json
import math
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[3]
V3 = ROOT / "results/gdn_mtp_utility_v3"
DATA = V3 / "progress_20261216"
PREVIOUS = ROOT / "deployment_variants/20261215"
if not __debug__:
    raise RuntimeError("Do not run with -O")

# Import the original prompt-cluster bootstrap with its frozen dependencies.
sys.path.insert(0, str(PREVIOUS))
from assemble import sources

with TemporaryDirectory() as folder:
    for name, src in sources("v3"):
        if name in {"prepare.py", "plan.py", "audit3.py", "stat3.py"}:
            (Path(folder) / name).write_bytes(src.read_bytes())
    sys.path.insert(0, folder)
    from stat3 import compare, pooled
    sys.path.pop(0)
sys.path.pop(0)


def read(file):
    return json.loads(file.read_text(encoding="utf-8"))


def table(file):
    with file.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def close(a, b):
    if str(a) == str(b):
        return True
    if a in (None, "") or b in (None, ""):
        return a in (None, "") and b in (None, "")
    try:
        return math.isclose(float(a), float(b), abs_tol=1e-9, rel_tol=1e-9)
    except (TypeError, ValueError):
        return False


def check_rows():
    meta = read(DATA / "prompts.json")
    manifest = read(DATA / "manifest.json")
    rules = read(V3 / "rules.json")
    rows = table(DATA / "requests.csv")
    counts = Counter()
    index = {}
    for group in ("speed8", "speed32"):
        assert rules[group]["forced"] == dict(rules[group]["v3"], restrict="one")
        assert rules[group]["v3"]["steps"] == [1, 2]
        assert sorted(v["idx"] for v in meta.values() if v["group"] == group) == list(range(16, 112))
    assert len(meta) == len({v["sha"] for v in meta.values()}) == 192
    assert len(rows) == manifest["expected_in_export"] == 7168
    for x in rows:
        for k in "repeat device input_tokens output_tokens first_tokens decode_tokens rounds proposed accepted checks".split():
            x[k] = int(x[k])
        for k in ("ttft", "seconds", "decode_seconds"):
            x[k] = float(x[k])
            assert math.isfinite(x[k]) and x[k] > 0
        name, m, r = x["key"], x["method"], x["repeat"]
        prompt = meta[name]
        scope = "core" if prompt["idx"] < 80 else "extend"
        assert scope == x["scope"] and x["group"] == prompt["group"]
        assert prompt["sha"] == x["input_sha256"] and prompt["length"] == x["input_tokens"]
        assert re.fullmatch("[0-9a-f]{64}", x["output_sha256"])
        assert x["device"] in (0, 1) and r in range(3 if scope == "core" else 2)
        assert x["stop"] in ("stop", "length")
        assert 1 == x["first_tokens"] < x["output_tokens"] <= 4096
        assert x["stop"] != "length" or x["output_tokens"] == 4096
        assert x["decode_tokens"] == x["output_tokens"] - x["first_tokens"]
        assert abs(x["decode_seconds"] + x["ttft"] - x["seconds"]) < 1e-5
        if m != "ar":
            assert 0 < x["rounds"] <= x["proposed"] <= 15 * x["rounds"]
            assert 0 <= x["accepted"] <= x["proposed"]
        tag = "ar" if m == "ar" else "online"
        assert x["source"] == f"{tag}-{scope}-r{r}-g{x['device']}"
        counts[x["source"]] += 1
        assert (name, m, r) not in index
        index[name, m, r] = x
    assert counts == manifest["record_counts"] and len(counts) == 20
    if "runs" in manifest:
        for run in manifest["runs"]:
            assert counts[run["tag"]] == run["verified_count"]
            assert run["controller"] == manifest["controller"]
            assert run["gpu"] == "NVIDIA GeForce RTX 4090" and run["seed"] == 1
            assert run["natural_stop"] and run["ring"] == 32 and run["kmax"] == 15
            if run["suite"] != "ar":
                assert run["target_split_count"] == run["draft_extend_split_count"] == 32
                assert run["target_widths"] == run["draft_extend_widths"] == list(range(2, 17))
    old = table(V3 / "core_r0/requests.csv")
    assert len(old) == manifest["previously_published"] == 1792
    for a in old:
        b = index[a["key"], a["method"], 0]
        for field in set(a) & set(b):
            if field in ("rounds", "proposed", "accepted", "checks") and a["method"] == "ar":
                assert b[field] == 0
            else:
                assert close(a[field], b[field]), (a["key"], a["method"], field)
        assert b["stop"] == a["finish"]
    print("7,168 records including 1,792 previously published. 20 verified jobs.")
    return rows, manifest


def metrics(rows):
    def total(k):
        return sum(x[k] for x in rows)

    n = len(rows)
    rounds = total("rounds")
    return dict(
        n=n, mean_tokens=total("output_tokens") / n,
        total_output_tokens=total("output_tokens"), decode_tokens=total("decode_tokens"),
        decode_s=total("decode_seconds"), tok_s=pooled(rows),
        ms_round=1000 * total("decode_seconds") / rounds if rounds else None,
        commit=total("decode_tokens") / rounds if rounds else None,
        depth=total("proposed") / rounds if rounds else None,
        accept_pct=100 * total("accepted") / total("proposed") if rounds else None,
        checks=total("checks") / rounds if rounds else None,
        capped=sum(x["stop"] == "length" for x in rows),
    )


def gain(a, b):
    return 100 * (pooled(a) / pooled(b) - 1)


def by_key(rows):
    d = defaultdict(list)
    for row in rows:
        d[row["key"]].append(row)
    return d


def align(a, b):
    def ids(s):
        return [(x["key"], x["device"], x["repeat"], x["input_sha256"]) for x in s]
    assert ids(a) == ids(b)


def summary(rows, manifest):
    results = defaultdict(list)
    for group in ("speed8", "speed32"):
        static = manifest["aliases"][group]["static"]
        seed = int(hashlib.sha256((group + "all").encode()).hexdigest()[:8], 16)
        for scope, n, reps in (("core", 64, 3), ("extend", 32, 2), ("common", 96, 2)):
            methods = defaultdict(list)
            for x in rows:
                if x["group"] == group and (scope == "common" or x["scope"] == scope) and x["repeat"] < reps:
                    methods[x["method"]].append(x)
            assert len(methods) == (13 if group == "speed8" else 15)
            for seq in methods.values():
                seq.sort(key=lambda x: (x["key"], x["repeat"]))
                assert len(seq) == n * reps
                assert all(len({x["device"] for x in sub}) == 2 for sub in by_key(seq).values())
            v = methods["v3"]
            for method, other in methods.items():
                align(v, other)
                t = metrics(other)
                results["performance"].append(dict(
                    scope=scope, group=group, method=method, prompts=n, repeats=reps,
                    decode_tok_s=t["tok_s"], e2e_tok_s=t["total_output_tokens"] / sum(x["seconds"] for x in other),
                    mean_output=t["mean_tokens"], sec_per_question=statistics.mean(x["seconds"] for x in other),
                    commit_per_round=t["commit"], checks=t["checks"], cap=t["capped"],
                ))
                if method == "v3":
                    continue
                identical = [(a, b) for a, b in zip(v, other) if a["output_sha256"] == b["output_sha256"]]
                results["paired"].append(dict(
                    scope=scope, group=group, ref=method, **compare(v, other, seed),
                    same=len(identical), same_gain_pct=gain(*zip(*identical)) if identical else None,
                ))
            if scope == "common":
                print(group, "V3", round(pooled(v), 3), "forced", round(pooled(methods["forced"]), 3))
            subsets = [2] if scope != "core" else [1, 2]
            for count in subsets:
                block = {m: [x for x in methods[m] if x["repeat"] < count] for m in ("v3", static, "forced", "v2")}
                diagnostics(results, group, scope, count, block)
    return results



def diagnostics(results, group, scope, reps, block):
    v = block["v3"]
    meta = dict(length=group, cohort=scope, repeats=reps)
    for m, b in block.items():
        align(v, b)
        results["breakdown"].append(dict(**meta, method=m, **metrics(b)))
        if m == "v3":
            continue
        x, y = metrics(v), metrics(b)
        aa, bb = by_key(v), by_key(b)
        gains = [gain(aa[k], bb[k]) for k in aa]
        same = {k for k in aa if all(p["output_sha256"] == q["output_sha256"] for p, q in zip(aa[k], bb[k]))}

        def change(metric):
            return 100 * (x[metric] / y[metric] - 1)

        results["contrast"].append(dict(
            **meta, reference=m, token_rate_gain_pct=gain(v, b),
            round_time_change_pct=change("ms_round"), commit_change_pct=change("commit"),
            check_change_pct=change("checks"), wins=sum(t > 0 for t in gains),
            median=statistics.median(gains), same_prompts=len(same),
            same_gain=gain([p for p in v if p["key"] in same], [q for q in b if q["key"] in same]) if same else None,
        ))
        if reps == 2 and m != "v2":
            for k in aa:
                skip = gain([p for p in v if p["key"] != k], [q for q in b if q["key"] != k])
                a1, b1 = metrics(aa[k]), metrics(bb[k])
                results["leave_one_out"].append(dict(
                    group=group, cohort=scope, reference=m, prompt_key=k,
                    gain=gain(v, b), gain_without=skip,
                    v3_len=a1["mean_tokens"], ref_len=b1["mean_tokens"],
                    v3_tps=a1["tok_s"], ref_tps=b1["tok_s"],
                    v3_commit=a1["commit"], ref_commit=b1["commit"],
                ))
    if reps != 2:
        return
    for method in ("v3", "forced"):
        for series in by_key(block[method]).values():
            assert len(series) == 2 and series[0]["output_sha256"] == series[1]["output_sha256"]
    for subset in ("both_eos", "either_at_cap", "all"):
        pairs = [(x, y) for x, y in zip(v, block["forced"])
                 if subset == "all" or (subset == "both_eos") == (x["stop"] == y["stop"] == "stop")]
        a, b = zip(*pairs)
        x, y = metrics(a), metrics(b)
        results["stop_groups"].append(dict(
            group=group, scope=scope, subset=subset, prompts=len(by_key(a)), paired_repeats=len(a),
            v3_tok_s=pooled(a), forced_tok_s=pooled(b), gain_pct=gain(a, b),
            v3_ms=x["ms_round"], forced_ms=y["ms_round"], v3_commit=x["commit"], forced_commit=y["commit"],
            v3_time_sum=x["decode_s"], forced_time_sum=y["decode_s"],
        ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Write recomputed CSV files to a new directory")
    opt = parser.parse_args()
    rows, manifest = check_rows()
    snapshot = [{k: v for k, v in x.items() if k not in ("source", "input_tokens")} for x in rows]
    serialized = json.dumps(snapshot, sort_keys=True, separators=(",", ":")).encode()
    assert hashlib.sha256(serialized).hexdigest() == manifest["records_sha256"]
    results = summary(rows, manifest)
    if opt.out:
        opt.out.mkdir(parents=True, exist_ok=False)
    for name, series in results.items():
        expected = table(DATA / (name + ".csv"))
        if name == "leave_one_out":
            def key(r):
                return (r["group"], r["cohort"], r["reference"], r["prompt_key"])
            expected.sort(key=key)
            series.sort(key=key)
        assert len(expected) == len(series)
        for i, (want, got) in enumerate(zip(expected, series)):
            assert want.keys() == got.keys(), (name, i)
            for field in want:
                assert close(want[field], got[field]), (name, i, field, want[field], got[field])
        if opt.out:
            with (opt.out / (name + ".csv")).open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=expected[0], lineterminator="\n")
                writer.writeheader()
                writer.writerows(series)
        print(name, len(series), "rows OK")


if __name__ == "__main__":
    main()
