"""Verify published Ling KV-budget timings, pairs and summary without GPU inputs."""
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
PAIR_FIELDS = ("decode_speedup", "ttft_speedup", "end_to_end_speedup",
               "delta_output_tokens", "delta_commit_per_round",
               "decode_tokens_per_verify_round_ratio", "effective_verify_round_rate_ratio")


def load(name):
    return json.loads((ROOT / name).read_bytes())


def stats(values):
    values = list(values)
    return dict(n=len(values), median=median(values), min=min(values), max=max(values)) if values else dict(n=0)


def verify_stats(actual, expected):
    assert actual.keys() == expected.keys()
    assert all(isclose(actual[k], expected[k], rel_tol=1e-12, abs_tol=1e-12) for k in actual)


def pair_metrics(a, b):
    a_decode, b_decode = (int(r["completion_tokens"]) - int(r["first_chunk_tokens"]) for r in (a, b))
    a_rounds, b_rounds = (int(r["rounds"]) for r in (a, b))
    ratio = lambda key: float(b[key]) / float(a[key])
    return dict(decode_speedup=ratio("decode_tok_s") if a_decode and b_decode else None,
                ttft_speedup=1 / ratio("ttft_seconds"), end_to_end_speedup=1 / ratio("end_to_end_seconds"),
                delta_output_tokens=int(b["completion_tokens"]) - int(a["completion_tokens"]),
                delta_commit_per_round=float(b["commit_per_round"]) - float(a["commit_per_round"]),
                decode_tokens_per_verify_round_ratio=(b_decode / b_rounds) / (a_decode / a_rounds) if a_decode else None,
                effective_verify_round_rate_ratio=(b_rounds / a_rounds) / ratio("decode_seconds"))


def verify():
    with (ROOT / "timing.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    manifest, summary = load("manifest.json"), load("summary.json")
    qualification = (ROOT / "qualification.json").read_bytes()
    assert sha256(qualification).hexdigest() == manifest["qualification_sha256"]
    inputs = manifest["inputs"]
    configs = {row["config"] for row in rows}
    layout = {(row["policy"], int(row["budget"])) for row in rows}
    indexed = {(row["config"], row["id"]): row for row in rows}
    assert len(indexed) == len(rows) == manifest["planned_requests"] == manifest["successful_requests"] == 144
    assert manifest["failures"] == 0 and len(configs) == len(layout) == 9 and len(inputs) == 16
    assert set(indexed) == {(config, case) for config in configs for case in inputs}
    assert [int(row["request_order"]) for row in rows] == list(range(1, 145))
    for row in rows:
        expected = inputs[row["id"]]
        assert row["device"] == manifest["execution"]["gpu"]
        assert row["input_sha256_uint32le"] == expected["input_sha256_uint32le"]
        assert int(row["prompt_tokens"]) == expected["prompt_tokens"]
        output, first, cap = (int(row[key]) for key in ("completion_tokens", "first_chunk_tokens", "output_limit"))
        assert 0 < first <= output <= cap == 1024 and int(row["cached_prompt_tokens"]) == 0
        assert row["finish_type"] == "stop" or (row["finish_type"] == "length" and output == cap)
        ttft, decode, total, rate = (float(row[key]) for key in (
            "ttft_seconds", "decode_seconds", "end_to_end_seconds", "decode_tok_s"))
        assert ttft > 0 and decode > 0 and isclose(ttft + decode, total)
        assert isclose(rate, (output - first) / decode)
        assert int(row["proposed_tokens"]) == 3 * int(row["rounds"])
        if int(row["remote"]) == 0:
            assert int(row["initial_refreshes"]) == int(row["decode_refreshes"]) == 0
        else:
            assert int(row["initial_refreshes"]) == 1

    group_fields = dict(generated="completion_tokens", decode="decode_tok_s", ttft="ttft_seconds",
                        end_to_end="end_to_end_seconds", commits="commit_per_round", refreshes="decode_refreshes")
    assert {r["config"] for r in summary["groups"]} == configs
    for group in summary["groups"]:
        sample = [indexed[group["config"], case] for case in inputs]
        assert group["requests"] == len(sample)
        assert group["finishes"] == Counter(r["finish_type"] for r in sample)
        assert group["no_refresh"] == sum(int(r["decode_refreshes"]) == 0 for r in sample)
        for field, column in group_fields.items():
            verify_stats(group[field], stats(float(r[column]) for r in sample))

    pairs = defaultdict(dict)
    for line in (ROOT / "paired.jsonl").read_text().splitlines():
        row = json.loads(line)
        key = row["relationship"], row["baseline"], row["candidate"]
        case = row["id"]
        assert case not in pairs[key]
        a, b = (indexed[row[k], case] for k in ("baseline", "candidate"))
        assert row["input_sha256_uint32le"] == a["input_sha256_uint32le"] == b["input_sha256_uint32le"]
        assert row["same_output"] == (a["output_sha256_uint32le"] == b["output_sha256_uint32le"])
        event = row["first_divergence"]
        assert (event is None) == row["same_output"]
        if event:
            assert set(event) == {"offset", "length_only"}
            assert 0 <= event["offset"] <= min(int(a["completion_tokens"]), int(b["completion_tokens"]))
        for field, expected in pair_metrics(a, b).items():
            if expected is None:
                assert row[field] is None
            else:
                assert isclose(row[field], expected, rel_tol=1e-12, abs_tol=1e-12)
        pairs[key][case] = row
    assert Counter(relation for relation, _, _ in pairs) == {
        "same_budget": 9, "same_policy": 6, "common_4096_recent_control": 8}
    assert all(set(sample) == set(inputs) for sample in pairs.values())
    assert len(summary["paired"]) == len(pairs)
    for item in summary["paired"]:
        group = list(pairs[item["relationship"], item["baseline"], item["candidate"]].values())
        subsets = dict(all=group, same_output=[r for r in group if r["same_output"]],
                       refresh_observed=[r for r in group if r["baseline_refreshes"] or r["candidate_refreshes"]])
        for key, sample in subsets.items():
            assert item[key]["pairs"] == len(sample)
            for field in PAIR_FIELDS:
                verify_stats(item[key][field], stats(r[field] for r in sample if r[field] is not None))
    print(f"Verified {len(rows)} requests across {len(configs)} configurations and {sum(map(len, pairs.values()))} pairs.")


if __name__ == "__main__":
    verify()
