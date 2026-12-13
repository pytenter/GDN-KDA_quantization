"""Recompute the December 13 public metrics with Python 3.9+ and no GPU."""

from collections import defaultdict
import csv
import gzip
from hashlib import sha256
import json
from math import isclose
from pathlib import Path

BASE = Path(__file__).resolve().parent
GROUPS = ("speed8", "speed32")


def read(path):
    return json.loads(path.read_bytes())


def rows(path, *, jsonl=False):
    with (gzip.open(path, "rt", encoding="utf8") if path.suffix == ".gz"
          else path.open(encoding="utf8")) as stream:
        yield from (map(json.loads, stream) if jsonl else csv.DictReader(stream))


def close(x, expected):
    assert isclose(x, expected, rel_tol=1e-8, abs_tol=1e-8), (x, expected)


def rate(group, n, t):
    return sum(int(x[n]) for x in group) / sum(float(x[t]) for x in group)


def check_sources():
    sources = read(BASE / "release-20261213-sources.json")
    assert len({s["path"] for s in sources}) == len(sources)
    for s in sources:
        assert sha256((BASE.parent / s["path"]).read_bytes()).hexdigest() == s["public_sha256"], s
    print(f"{len(sources)} deployment files matched their public SHA-256")


def long_decode():
    for name in ("gdn_replay_kv_tune", "gdn_replay_draft_extend_long"):
        root = BASE / name
        receipt = read(root / "results/winner/complete.json")
        assert receipt["passed"] and receipt["output_tokens"] == 81920
        rounds = list(rows(root / "clean-rounds.jsonl", jsonl=True))
        for w in read(root / "long-summary.json")["windows"]:
            g = [x for x in rounds if x["point"] == w["point"]]
            assert len(g) == w["timed_rounds"]
            assert sum(x["tokens"] for x in g) == w["timed_tokens"]
            close(rate(g, "tokens", "wall_ms") * 1000, w["tok_s"])
            print(f"{name} {w['point']} {w['tok_s']:.3f} tok/s")


def fixed_and_paired():
    d = BASE / "gdn_mtp_depth_scan"
    records = list(rows(d / "requests.csv"))
    assert len(records) == 864
    assert len({(r["input_id"], r["k"], r["repeat"]) for r in records}) == 864
    for x in read(d / "summary.json")["results"]:
        group = [r for r in records if r["dataset"] == x["dataset"] and int(r["k"]) == x["k"]]
        assert len(group) == x["requests"] == 48
        close(rate(group, "decode_tokens", "decode_seconds"), x["tok_s"])
    d = BASE / "gdn_mtp_paired_replay"
    trials = list(rows(d / "rounds.csv"))
    assert len({(r["prefix_sha256"], r["k"], r["repeat"]) for r in trials}) == len(trials) == 4320
    assert all(int(x["graph_width"]) == int(x["k"]) + 1 for x in trials)
    by_length = read(d / "summary.json")["by_length"]
    for g in GROUPS:
        for depth in range(3, 8):
            group = [r for r in trials if r["group"] == g and int(r["k"]) == depth]
            for typ, key in (("actual", "actual_n"), ("reference", "ref_n")):
                close(rate(group, key, "wall_ns") * 1e9, by_length[g]["all"][typ]["fixed"][str(depth)]["tok_s"])
    print("Verified 864 fixed-depth requests and 4,320 paired round timings")


def offline(root):
    records = defaultdict(list)
    seen = set()
    for r in rows(root / "prefix-timing.csv.gz"):
        key = (r["prefix"], int(r["k"]), int(r["repeat"]))
        assert int(r["verify_width"]) == key[1] + 1 and key not in seen
        seen.add(key)
        if r["role"] == "test" and int(r["strict"]):
            assert r["same"] == "True" and int(r["accepted"]) + 1 == int(r["committed"])
            records[key[:2]].append(r)
    assert len(seen) == 75315 and len(records) == 1194 * 5
    assert all(len(group) == 3 for group in records.values())
    totals = defaultdict(lambda: [0, 0.0, 0])
    prefixes = set()
    for a in rows(root / "actions.jsonl.gz", jsonl=True):
        assert a["role"] == "test" and a["prefix"] not in prefixes
        prefixes.add(a["prefix"])
        for name, choice in a["options"].items():
            trials = records[a["prefix"], choice["k"]]
            assert len(trials) == 3 and all(x["key"] == a["key"] for x in trials)
            value = totals[a["group"], name]
            value[0] += sum(int(x["committed"]) for x in trials)
            value[1] += sum(int(x["wall_ns"]) for x in trials) / 1e9 + 3 * choice["overhead_ms"] / 1000
            value[2] += 1
    assert len(prefixes) == 1194
    for g, summary in read(root / "offline-policy.json")["test"].items():
        for name, row in summary["methods"].items():
            n, t, samples = totals[g, name]
            assert samples == row["n"]
            close(n / t, row["net"])
            if name in (summary["fixed"], "utility", "single", "oracle"):
                print(f"Replay {g} {name} {samples} prefixes, {n/t:.3f} net tok/s")


def online(root):
    table = read(root / "online-results.json")
    snapshot = read(root / "snapshot.json")
    assert table["completed"] == snapshot["completed"] == 896 and not table["passed"]
    assert table["completed"] + len(table["missing"]) == table["planned"] == 5376
    prompts = {r["key"]: r for r in read(root / "new-test.json")["prompts"]}
    assert len(prompts) == 128
    groups = defaultdict(list)
    unique = set()
    for r in rows(root / "timing.csv"):
        uid = (r["key"], r["method"], r["repeat"])
        p = prompts[r["key"]]
        assert uid not in unique and r["panel"] == "primary" and r["repeat"] == "0"
        unique.add(uid)
        assert r["input_sha256"] == p["input_sha256"] and r["prompt_id"] == p["prompt_id"]
        assert int(r["input_tokens"]) == p["prompt_tokens"] and r["group"] == p["group"]
        assert int(r["output_tokens"]) - int(r["first_tokens"]) == int(r["decode_tokens"])
        assert r["finish"] == "stop" or (r["finish"] == "length" and int(r["output_tokens"]) == 4096)
        groups[r["group"], r["method"]].append(r)
    assert len(unique) == snapshot["completed"] and len(groups) == 28
    for g in GROUPS:
        methods = table["table"]["primary"][g]["methods"]
        for m, result in methods.items():
            sample = groups[g, m]
            assert len(sample) == 32 and {r["key"] for r in sample} == {r["key"] for r in groups[g, "ar"]}
            value = rate(sample, "decode_tokens", "decode_seconds")
            close(value, result["decode"]["value"])
            close(rate(sample, "output_tokens", "seconds"), result["end_to_end"]["value"])
            if m != "ar":
                close(rate(sample, "round_tokens", "rounds"), result["committed"])
            print(f"Primary repeat 0 {g} {m} {value:.3f} tok/s")


def livecodebench():
    d = BASE / "table1_gpqa_livecodebench/gdn_fp_20261213"
    data = list(rows(d / "cases.jsonl", jsonl=True))
    counts = read(d / "summary.json")
    assert len(data) == len({r["question_id"] for r in data}) == 182
    assert all((r["configuration"], r["model"], r["seed"], r["task"]) == (1, "gdn", 1, "lcb") for r in data)
    assert all(r["public_tests"] > 0 and r["hidden_tests"] > 0 for r in data)
    assert counts["scored"] == counts["generated"] == len(data)
    assert sum(r["correct"] for r in data) == counts["correct"] == 99
    invalid = {r["case"] for r in data if r["score_status"] == "invalid_model_answer"}
    truncated = {r["case"] for r in data if r["stop"] == "length"}
    assert invalid == truncated and len(invalid) == counts["length"] == counts["invalid"] == 61
    close(counts["correct"] / len(data), counts["pass_at_1"])
    print(f"LiveCodeBench 99/182, pass@1 {counts['pass_at_1']:.3%}")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable Python assertions for this audit")
    check_sources()
    long_decode()
    fixed_and_paired()
    offline(BASE / "gdn_mtp_early_decision")
    online(BASE / "gdn_mtp_early_decision")
    livecodebench()
