"""Validate run identity, receipts, and qualification independently of the engine."""
from array import array
from hashlib import sha256
import json
import os
from pathlib import Path

GPU = os.environ.get("GDN_BUDGET_GPU_UUID")
ORDER = ("C1024","D1024","F1024","F2048","C2048","D2048","D4096","F4096","C4096",
         "C8192","D8192","F8192")
POLICIES = {"C": "仅保留最近历史", "D": "原始 RIFT 动态刷新", "F": "目标引导刷新"}


def load(path):
    return json.loads(path.read_text())


def ids_sha(ids):
    return sha256(array("I", ids).tobytes()).hexdigest()


def receipt(root, path, config, phase):
    row = load(path)
    assert row["policy"] + str(row["budget"]) == config and row["phase"] == phase
    engine = path.parent.parent
    manifest = load(engine / "manifest.json")
    assert manifest["gpu_uuid"] == GPU and manifest["phase"] == phase
    assert set(manifest["sources"]) >= {"source/run_speed.py", "source/direct_kv.py", "source/draft.py"}
    for name, digest in manifest["sources"].items():
        assert sha256((root / name).read_bytes()).hexdigest() == digest, name
    assert row["id"] in manifest["cases"] and path.parent.name == row["id"]
    canonical = load(root / "input_manifest.json")[row["id"]]
    assert all(row[name] == v for name, v in canonical.items())
    assert ids_sha(row["output_ids"]) == row["output_sha256_uint32le"]
    assert len(row["output_ids"]) == row["completion_tokens"] and 0 < row["completion_tokens"] <= 1024
    assert row["graph"] and row["recurrent_layer_count"] == 24
    assert row["target_attention_layers"] == list(range(3, 32, 4))
    assert row["finish"]["type"] in ("stop", "length")
    cap = 1024 if phase == "formal" else 384
    assert row["max_new_tokens"] == cap
    assert row["finish"]["type"] != "length" or row["completion_tokens"] == cap
    assert row["proposed_tokens"] == row["rounds"] * 3
    assert 0 <= row["accepted_tokens"] <= row["proposed_tokens"]
    assert row["decode_tok_s"] == (row["completion_tokens"] - row["first_chunk_tokens"]) / row["decode_seconds"]
    refresh = row["refresh"]
    if config.startswith("C"):
        assert refresh["initial"] == refresh["decode"] == 0
    else:
        assert refresh["initial"] == 1 and refresh["events"][0]["history"] == row["prompt_tokens"]
        assert len(refresh["events"]) == 1 + refresh["decode"]
        due = row["prompt_tokens"] + 128
        for event in refresh["events"][1:]:
            n = event["history"]
            assert event["phase"] == "decode" and due <= n < due + 4
            due += 128
    return row


def rows(root, block, config):
    known = {}
    attempts = root / "attempts" / block / config
    expected = set(load(root / "jobs" / f"{block}.json"))
    for path in sorted(attempts.glob("*/*/result.json")):
        row = receipt(root, path, config, "formal")
        case = row["id"]
        assert case in expected
        if case not in known:
            known[case] = (row, path)
    return known


def qualification(root):
    bundle = root / "qualification"
    all_rows = {}
    for config in ORDER:
        candidate = bundle / config
        complete = load(candidate / "complete.json")
        assert (candidate / "exit.code").read_text().strip() == "0"
        assert complete["requests"]
        required = ("read-decode1.json", "read-decode2.json", "read-extend.json")
        budget = int(config[1:])
        cases = {}
        for qid in complete["requests"]:
            p = candidate / qid
            row = receipt(root, p / "result.json", config, "qual")
            if not all((p / name).exists() for name in required):
                continue
            target = load(p / "target-full-history.json")
            assert target["full_prefix"] >= row["prompt_tokens"] and target["verified_actual_cache_mapping"]
            chunks = [json.loads(line) for line in (p / "prefill-chunks.jsonl").read_text().splitlines()]
            prefix = 0
            for chunk in chunks:
                assert chunk["prefix"] == prefix and chunk["dense"]
                prefix += chunk["count"]
            assert len(chunks) > 1 and prefix == row["prompt_tokens"]
            after = tuple(name.replace("read-", "read-after-refresh-") for name in required)
            if row["refresh"]["decode"]:
                # The last response may terminate directly after an accepted round.
                assert all((p / name).is_file() for name in after[:2])
            for name in (*required, *(name for name in after if (p/name).is_file())):
                audit = load(p / name)
                assert audit["count"] == budget and audit["heads"] == 4 and audit["actual_slots_match"]
                assert audit["verified_graph_replays"] > 0
                assert audit["history"] > budget and len(audit["logical_positions"]) == 4
                for head in audit["logical_positions"]:
                    assert len(head) == len(set(head)) == budget + audit["private"]
                    assert max(head[:budget]) < audit["history"]
            events = [load(x) for x in sorted(p.glob("refresh-*.json"))]
            assert len(events) == row["refresh"]["initial"] + row["refresh"]["decode"]
            cases[qid] = events
        assert cases, (config, "no actual index evidence")
        if not config.startswith("C"):
            assert any(len(events) > 1 for events in cases.values()), (config, "no decode refresh")
            for events in cases.values():
                assert events[0]["prefill"] and events[0]["source"] == "draft" and events[0]["query_count"] == 64
                for event in events[1:]:
                    assert not event["prefill"] and event["gpu_ms"] > 0
                    if config.startswith("D"):
                        assert event["source"] == "draft" and event["query_count"] == 64
                    else:
                        assert event["source"] == "target_final_full_attention" and event["query_count"] == 1
                        assert event["target_layer"] == 31 and event["target_committed_history"] == event["history"]
                        assert event["target_query_position"] == event["history"] - 1
                        assert event["logical_positions_mapped_to_draft"]
        all_rows[config] = cases
    paired = {}
    for budget in (1024,2048,4096,8192):
        d, f = all_rows[f"D{budget}"], all_rows[f"F{budget}"]
        common = sorted(d.keys() & f.keys())
        assert common
        for qid in common:
            assert (d[qid][0]["positions"], d[qid][0]["heads"]) == (f[qid][0]["positions"], f[qid][0]["heads"]), (budget, qid)
        paired[str(budget)] = common
    return all_rows, paired
