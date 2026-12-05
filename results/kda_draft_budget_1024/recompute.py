"""Recheck the public 1,024-token supplement and its archived same-card pairs."""
from collections import Counter, defaultdict
from hashlib import sha256
from math import isclose
from pathlib import Path
from statistics import median
import csv
import json


ROOT = Path(__file__).resolve().parent
METRICS = {
    "decode_speedup": ("decode_tok_s", True),
    "ttft_speedup": ("ttft_seconds", False),
    "end_to_end_speedup": ("end_to_end_seconds", False),
}


def load(name):
    return json.loads((ROOT / name).read_bytes())


def table(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def close(a, b):
    return isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)


def describe(values):
    return dict(n=len(values), median=median(values), min=min(values), max=max(values)) if values else {"n": 0}


def check_stats(expected, values):
    actual = describe(list(values))
    assert actual.keys() == expected.keys()
    assert all(close(actual[k], expected[k]) for k in actual)


def verify():
    manifest, summary = load("manifest.json"), load("summary.json")
    qualification_path = ROOT / "qualification.json"
    assert sha256(qualification_path.read_bytes()).hexdigest() == manifest["qualification_sha256"]
    gate = load("qualification.json")["initial_comparisons"]
    assert len(gate) == 2 and all(r["identical_indices"] and r["initial_read_overlap"] == 1024 for r in gate)
    ids = set(manifest["dataset"]["initial"])
    assert len(ids) == 16
    new, merged = (table(ROOT / name) for name in ("timing.csv", "timing_combined.csv"))
    prior_table = ROOT.parent / "kda_draft_budget_ablation" / "timing.csv"
    assert sha256(prior_table.read_bytes()).hexdigest() == manifest["prior_timing_sha256"]
    prior = table(prior_table)
    old_rows = {(r["config"], r["id"]):r for r in prior}
    rows = {(r["config"], r["id"]):r for r in merged}
    assert len(new) == manifest["new_requests"] == summary["new_requests"] == 48
    assert len(prior) == len(old_rows) == manifest["prior_requests"] == summary["previous_requests"] == 144
    assert len(rows) == len(merged) == 192 and summary["run_failures"] == 0
    assert new == [r for r in merged if r["budget"] == "1024"]
    configs = {r["config"] for r in merged}
    assert len(configs) == 12 and set(rows) == {(mode, case) for mode in configs for case in ids}
    for r in merged:
        source = manifest["inputs"][r["id"]]
        assert r["status"] == "ok" and r["gpu"] == manifest["same_card_and_execution"]["gpu"]
        assert int(r["prompt_tokens"]) == source["prompt_tokens"]
        assert r["input_sha256_uint32le"] == source["input_sha256_uint32le"]
        assert r["finish_type"] in ("stop","length") and 0 < int(r["completion_tokens"]) <= 1024
        assert r["finish_type"]!="length" or int(r["completion_tokens"])==1024
        decode = float(r["decode_seconds"])
        assert close(decode + float(r["ttft_seconds"]), float(r["end_to_end_seconds"]))
        assert close((int(r["completion_tokens"])-int(r["first_chunk_tokens"]))/decode, float(r["decode_tok_s"]))
        if r["budget"] != "1024":
            old = old_rows[r["config"],r["id"]]
            for field in ("input_sha256_uint32le","output_sha256_uint32le","source_result_sha256",
                          "source_refresh_sha256","decode_tok_s","ttft_seconds","end_to_end_seconds"):
                assert old[field] == r[field]
    assert configs == {g["config"] for g in summary["groups"]}
    for group in summary["groups"]:
        sample = [rows[group["config"],case] for case in ids]
        assert group["requests"] == len(sample)
        assert group["finishes"] == Counter(r["finish_type"] for r in sample)
        for name in ("decode_tok_s","ttft_seconds","end_to_end_seconds",
                     "commit_per_round","initial_refreshes","decode_refreshes","completion_tokens"):
            check_stats(group[name], (float(r[name]) for r in sample))

    pairs = defaultdict(dict)
    for line in (ROOT / "paired.jsonl").read_text().splitlines():
        row = json.loads(line)
        key = row["baseline"], row["candidate"]
        case = row["id"]
        assert case not in pairs[key]
        a,b = (rows[name,case] for name in key)
        assert b["budget"]=="1024"
        assert row["input_sha256_uint32le"] == a["input_sha256_uint32le"] == b["input_sha256_uint32le"]
        assert row["same_output"] == (a["output_sha256_uint32le"] == b["output_sha256_uint32le"])
        assert (row["first_divergence"] is None) == row["same_output"]
        for key_,(field,is_rate) in METRICS.items():
            av,bv = float(a[field]),float(b[field])
            ratio = bv/av if is_rate else av/bv
            assert close(row[key_],ratio)
        pairs[key][case] = row
    assert len(pairs)==30 and all(set(group)==ids for group in pairs.values())
    for item in summary["paired"]:
        group = list(pairs[item["baseline"],item["candidate"]].values())
        groups = dict(all=group, identical_output=[r for r in group if r["same_output"]],
                      generated_refresh=[r for r in group if r["all_enabled_refreshed"]])
        sample = groups[item["subset"]]
        assert item["matched"]==len(sample)
        for name in METRICS:
            check_stats(item[name], (r[name] for r in sample))
    print(f"Verified {len(configs)} configurations, {len(new)} new, {len(prior)} archived, {sum(map(len,pairs.values()))} pairs.")


if __name__ == "__main__":
    verify()
