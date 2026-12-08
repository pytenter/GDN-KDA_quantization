"""Audit archived 128K RULER quality and 32K D/F timing without rerunning inference."""

from argparse import ArgumentParser
from collections import Counter
import csv
from hashlib import sha256
from math import isclose, isfinite
from pathlib import Path
from statistics import median
import json
import os
import re

from common import BUDGETS, ROOT, SCORE_SHA, UPSTREAM, hash_file, load, save, seal_score, token_hash
from official_metric import string_match_all


REPO = ROOT.parents[1]
WORKSPACE = REPO.parent
OLD_RULER = WORKSPACE / "GDN_KDA_HADAMARD_MIXED_WRITEBACK_20261128/run/ling_ruler_v1_cd_128k_20261205"
OLD_GDN = REPO / "run/gdn_draft_budget_ablation_20261206"
OLD_KDA = tuple(REPO / "run" / name for name in
                ("kda_draft_budget_ablation_20261205", "kda_draft_budget_1024_20261205"))
REFERENCE = ROOT / "reference"
RULER_MANIFEST_SHA = "a8faa07a37f593c0709dbef57b22fcd2ab7dc6fd9a8d91a66650882c22b7178a"
GDN_GPU = os.environ.get("RULER_GDN_GPU_UUID")
KDA_POLICIES = {"原始 RIFT 动态刷新": "D", "目标引导的草稿 KV 刷新": "F"}
KDA_32K_SHAS = ("4b758bfe00fb89bf2b19161f48c1755d6ffface6e8c3ec881ad8b27eb72d4b95",
               "f8d2d168686a3cdb526a3c9d776e102421649019878ceeb18f3b477cad4c9322")


def receipt(path):
    return dict(path=str(path.relative_to(WORKSPACE)), sha256=hash_file(path))


def clean(answer):
    return re.sub(r"[\x00-\x1f]", "\n", answer.strip()).strip()


def load_index(path):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    indexed = {row["id"]: row for row in rows}
    assert len(rows) == len(indexed), path
    return indexed


def old_ruler_result(path, case, arm, phase, tokenizer):
    row = load(path)
    assert (row["id"], row["arm"], row["phase"]) == (case["id"], arm, phase)
    assert row["prompt_tokens"] == case["length"] and row["prompt_sha256_uint32le"] == case["prompt_sha256_uint32le"]
    assert row["cached_prompt_tokens"] in (0, None) and 0 < len(row["output_ids"]) <= 128
    assert row["proposed_drafts"] == 3 * row["rounds"] and 0 <= row["accepted_drafts"] <= row["proposed_drafts"]
    assert 156895 not in row["output_ids"][:-1]
    if row["finish"]["type"] == "stop":
        assert row["output_ids"][-1] == row["finish"]["matched"] == 156895
    else:
        assert row["finish"]["type"] == "length" and len(row["output_ids"]) == 128 and row["output_ids"][-1] != 156895
    if tokenizer:
        assert tokenizer.decode(row["output_ids"], skip_special_tokens=True) == row["answer"]
    return row


def old_first_selection(path, case, result):
    assert hash_file(path) == result["first_refresh_sha256"]
    row = load(path)
    history = case["length"] - 1
    assert row["history"] == row["last_query"] == history and row["next_due"] == history + 128
    assert row["previous"] == -1 and row["old_limit_exclusive"] == history - 2048
    assert row["observers"] == 64 and row["block_size"] == 128 and row["kv_heads"] == 1
    early, = row["selected_early_by_kv_head"]
    assert len(early) == len(set(early)) == 2048 and all(0 <= i < history - 2048 for i in early)
    return set(early).union(range(history - 2048, history))


def audit_old_initial_read(case, tokenizer, formal_selected):
    root = OLD_RULER / "collected/audit"
    ident = case["id"]
    history = case["length"] - 1
    gold = {"C": set(range(history - 4096, history)), "D": formal_selected}
    evidence = dict(id=ident)
    devices = set()
    for arm in "CD":
        unit = root / arm / ident
        result = old_ruler_result(unit / "result.json", case, arm, "audit", tokenizer)
        devices.add(result["gpu"])
        path = unit / "read-ruler-prefill-last.json"
        trace = load(path)
        assert hash_file(path) == result["first_read_sha256"]
        assert trace["history"] == history and trace["query_count"] == case["length"]
        assert trace["physical_addresses_verified"] and trace["positions_are_absolute"]
        assert trace["kv_heads"] == 1 and trace["proposal_suffix"] == 1
        if arm == "D":
            selected = old_first_selection(unit / "refresh-0001.json", case, result)
            assert selected == formal_selected
        assert len(trace["positions"]) == 4096 and set(trace["positions"]) == gold[arm]
        evidence[arm] = dict(result=receipt(unit / "result.json"), read=receipt(path))
    assert len(devices) == 1
    return evidence


def ruler_quality(ling_path):
    source_manifest = OLD_RULER / "data/manifest.json"
    assert hash_file(source_manifest) == RULER_MANIFEST_SHA
    archived = load(source_manifest)
    assert (archived["task"], archived["upstream_commit"], archived["data_seed"], archived["length_limit"]) == (
        "niah_multivalue", UPSTREAM, 42, 131072)
    current_path = ROOT / "inputs/kda/manifest.json"
    current = {case["id"]: case for case in load(current_path)["cases"]}
    public_path = REFERENCE / "ling-ruler-cd4096-cases.jsonl"
    public = load_index(public_path)
    assert len(current) == len(public) == len(archived["cases"]) == 100
    tokenizer = None
    if ling_path:
        from prepare_inputs import load_tokenizer
        tokenizer = load_tokenizer(ling_path, archived["tokenizer_sha256"])

    details, real_reads = [], []
    predictions = {arm: [] for arm in "CD"}
    references = []
    for case in archived["cases"]:
        ident = case["id"]
        assert current[ident] == case
        assert public[ident]["prompt_sha256"] == case["prompt_sha256_uint32le"]
        assert public[ident]["prompt_tokens"] == case["length"]
        raw_path = OLD_RULER / "data" / f"{ident}.u32"
        assert raw_path.stat().st_size == 4 * case["length"] and hash_file(raw_path) == case["prompt_sha256_uint32le"]
        assert hash_file(ROOT / "inputs/kda" / raw_path.name) == case["prompt_sha256_uint32le"]
        units = {arm: OLD_RULER / "collected/formal" / arm / ident for arm in "CD"}
        arms = {arm: old_ruler_result(unit / "result.json", case, arm, "formal", tokenizer)
                for arm, unit in units.items()}
        assert arms["C"]["gpu"] == arms["D"]["gpu"]
        actual_equal = arms["C"]["output_ids"] == arms["D"]["output_ids"]
        assert actual_equal == public[ident]["result_tokens_identical"]
        first_path = units["D"] / "refresh-0001.json"
        selected = old_first_selection(first_path, case, arms["D"])
        assert not list(units["C"].glob("refresh-*.json"))
        assert sorted(units["D"].glob("refresh-*.json")) == [first_path]
        assert public[ident]["d_refresh_count"] == 1
        if case["index"] < 3:
            real_reads.append(audit_old_initial_read(case, tokenizer, selected))
        details.append(dict(id=ident, prompt_sha256=case["prompt_sha256_uint32le"], gpu=arms["C"]["gpu"],
                            output_identical=actual_equal, arms={}, evidence={}, first_selection=receipt(first_path)))
        paired = details[-1]
        references.append(case["outputs"])
        for arm, result in arms.items():
            predictions[arm].append(clean(result["answer"]))
            score = seal_score(result["answer"], case["outputs"])
            assert len(score["hits"]) == public[ident]["arms"][arm]["correct_values"]
            paired["arms"][arm] = dict(**score, output_sha256=token_hash(result["output_ids"]),
                                       result=receipt(units[arm] / "result.json"))
        old_public_evidence = iter(public[ident]["evidence"])
        for value, item in case["evidence"].items():
            lo, hi = item["tokens"]
            positions = set(range(lo, hi))
            far = hi <= case["length"] - 1 - 4096
            full = positions.issubset(selected)
            overlap = len(positions.intersection(selected))
            assert next(old_public_evidence) == dict(d_full=full, d_overlap=bool(overlap), far=far)
            paired["evidence"][value] = dict(tokens=[lo, hi], far=far, full_D=full, overlap_D=overlap)

    aggregate = {arm: dict(official_recall_percent=string_match_all(predictions[arm], references),
                           all_four=sum(row["arms"][arm]["all_four"] for row in details)) for arm in "CD"}
    differences = [len(x["arms"]["D"]["hits"]) - len(x["arms"]["C"]["hits"]) for x in details]
    far = [evidence for row in details for evidence in row["evidence"].values() if evidence["far"]]
    counts = dict(total=len(far), fully_visible=sum(e["full_D"] for e in far),
                  partly_or_fully_visible=sum(e["overlap_D"] > 0 for e in far))
    return dict(usage="historical quality and initial evidence only; prior 4K D does not count as new timing",
                new_timing_requests=0, historical_pairs=len(details), officially_rescored=True,
                answer_redecoded=bool(tokenizer), identical_outputs=sum(r["output_identical"] for r in details),
                recovered_more=dict(D=sum(x > 0 for x in differences), C=sum(x < 0 for x in differences),
                                    equal=sum(x == 0 for x in differences)), arms=aggregate,
                historical_gpu_pair_counts=dict(sorted(Counter(x["gpu"] for x in details).items())),
                first_selection_far_evidence=counts, generation_refresh_requests=0,
                actual_head_read_diagnostic_pairs=real_reads,
                provenance=[receipt(source_manifest), receipt(current_path), receipt(public_path),
                            receipt(OLD_RULER / "upstream/official_metric.py")], rows=details)


def csv_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def historical_json_sha(value):
    return sha256((json.dumps(value, indent=2) + "\n").encode()).hexdigest()


def kda_events():
    items, provenance = {}, []
    for base, expected in zip(OLD_KDA, KDA_32K_SHAS):
        path = base / "receipts.json"
        assert hash_file(path) == expected
        doc = load(path)
        for attempt in doc["attempts"]:
            manifest = attempt["manifest"]
            assert manifest["phase"] == "formal"
            assert historical_json_sha(manifest) == attempt["evidence"]["manifest.json"]
            for raw in attempt["rows"]:
                result = raw["result"]
                refresh = raw["refresh"]
                assert historical_json_sha(result) == raw["source_result_sha256"]
                assert historical_json_sha(refresh) == raw["source_refresh_sha256"]
                assert token_hash(result["output_ids"]) == result["output_sha256_uint32le"]
                assert result["completion_tokens"] == len(result["output_ids"])
                assert result["input_sha256_uint32le"] == doc["inputs"][result["id"]]["input_sha256_uint32le"]
                index = (doc["run"], attempt["key"], result["id"])
                assert index not in items
                items[index] = dict(raw, gpu=manifest["gpu_uuid"])
        provenance.append(receipt(path))
    return items, provenance


def verify_events(events, model, prompt, completion, refresh_count):
    assert events["initial"] == 1 and events["decode"] == refresh_count
    first, *subsequent = events["events"]
    assert first["phase"] == "prefill" and first["history"] == prompt - (model == "kda")
    assert len(subsequent) == refresh_count and all(x["phase"] == "decode" for x in subsequent)
    history = [event["history"] for event in subsequent]
    first_history = first["history"]
    assert history == sorted(set(history)) and all(x >= first_history + 128 for x in history)
    assert all(x <= first_history + completion + 3 for x in history)
    # A speculative round can add at most four tokens. Require at least five
    # committed output tokens strictly beyond recorded history, after excluding
    # the prefill output, so a terminal or in-flight round alone cannot qualify.
    remaining_tokens = [completion - 1 - (position - first_history) for position in history]
    return dict(prefill_history=first_history, decode_history=history,
                committed_after_recorded_refresh=remaining_tokens,
                effective_refresh=any(remaining >= 5 for remaining in remaining_tokens))


def speedbench_rows(model):
    path = REFERENCE / f"{model}-32k-timing.csv"
    if model == "gdn":
        refresh_path = REFERENCE / "gdn-32k-refresh.json"
        sources = load(refresh_path)
        gdn_inputs = OLD_GDN / "input_manifest.json"
        input_manifest = load(gdn_inputs)
        driver = OLD_GDN / "drive.sh"
        assert f"gpu={GDN_GPU}\n" in driver.read_text()
        assert hash_file(OLD_GDN / "report/timing.csv") == hash_file(path)
        provenance = [receipt(refresh_path), receipt(gdn_inputs), receipt(driver)]
    else:
        sources, provenance = kda_events()

    values = {}
    for row in csv_rows(path):
        code = row["policy"] if model == "gdn" else KDA_POLICIES.get(row["policy"])
        if code not in ("D", "F"):
            continue
        ident = row["id"]
        if model == "gdn":
            assert row["phase"] == "formal" and row["graph"] == "True" and row["max_new_tokens"] == "1024"
            assert row["input_sha256_uint32le"] == input_manifest[ident]["input_sha256_uint32le"]
            locator = row["source"]
            raw = sources[locator]
            gpu = GDN_GPU
            refresh_count = int(row["decode_refresh"])
        else:
            assert row["status"] == "ok" and row["output_limit"] == "1024"
            item = sources[row["run_id"], row["attempt"], ident]
            for field in ("source_refresh_sha256", "source_result_sha256"):
                assert row[field] == item[field]
            raw = dict(item["result"], refresh=item["refresh"])
            for field in ("decode_tok_s", "ttft_seconds", "decode_seconds", "end_to_end_seconds", "commit_per_round"):
                assert float(row[field]) == raw[field]
            gpu = item["gpu"]
            locator = row["source_result_sha256"]
            refresh_count = int(row["decode_refreshes"])
        assert raw["id"] == ident
        for key in ("input_sha256_uint32le", "output_sha256_uint32le", "prompt_tokens", "completion_tokens"):
            assert row[key] == str(raw[key]), (model, ident, key)
        prompt, completion = raw["prompt_tokens"], raw["completion_tokens"]
        event_report = verify_events(raw["refresh"], model, prompt, completion, refresh_count)
        key = (int(row["budget"]), ident, code)
        assert key not in values
        metrics = {field: float(row[field]) for field in ("decode_tok_s", "ttft_seconds", "end_to_end_seconds",
                                                        "decode_seconds", "commit_per_round")}
        assert all(isfinite(value) and value > 0 for value in metrics.values())
        assert isclose(metrics["decode_tok_s"], (completion - int(row["first_chunk_tokens"])) / metrics["decode_seconds"])
        values[key] = dict(**metrics, gpu=gpu, source=locator, prompt_hash=raw["input_sha256_uint32le"],
                           output_hash=raw["output_sha256_uint32le"], output_tokens=completion, **event_report)
    assert len(values) == 128
    return values, [receipt(path), *provenance]


def distribution(values):
    return dict(n=len(values), median=median(values), range=[min(values), max(values)]) if values else dict(n=0)


def paired_summary(pairs):
    return dict(n=len(pairs), output_identical=sum(x["output_identical"] for x in pairs),
                **{metric: distribution([pair[metric] for pair in pairs]) for metric in
                   ("decode_speedup_F_over_D", "ttft_speedup_D_over_F", "end_to_end_speedup_D_over_F",
                    "commit_tokens_per_round_delta_F_minus_D")})


def speedbench(model):
    values, provenance = speedbench_rows(model)
    output = []
    for budget in sorted(BUDGETS):
        identifiers = sorted({ident for group, ident, _ in values if group == budget})
        assert len(identifiers) == 16
        pairs = []
        for ident in identifiers:
            left, right = (values[budget, ident, policy] for policy in "DF")
            assert left["gpu"] == right["gpu"] and left["prompt_hash"] == right["prompt_hash"]
            pairs.append(dict(id=ident, gpu=left["gpu"], D=left, F=right,
                              output_identical=left["output_hash"] == right["output_hash"],
                              both_effective=left["effective_refresh"] and right["effective_refresh"],
                              decode_speedup_F_over_D=right["decode_tok_s"] / left["decode_tok_s"],
                              ttft_speedup_D_over_F=left["ttft_seconds"] / right["ttft_seconds"],
                              end_to_end_speedup_D_over_F=left["end_to_end_seconds"] / right["end_to_end_seconds"],
                              commit_tokens_per_round_delta_F_minus_D=right["commit_per_round"] - left["commit_per_round"]))
        active = [pair for pair in pairs if pair["both_effective"]]
        output.append(dict(budget=budget, all=paired_summary(pairs), effective_both=paired_summary(active),
                           output_identical=paired_summary([p for p in pairs if p["output_identical"]]),
                           effective_and_output_identical=paired_summary([p for p in active if p["output_identical"]]),
                           pairs=pairs))
    return dict(dataset="SPEED-Bench v1.1 throughput_32k/test low_entropy",
                dataset_revision="fa4e669bee2a4393c56aa8ed05a7c667897f9590",
                criterion="both D and F each have a decode refresh followed by at least five committed tokens beyond its history, excluding the prefill output",
                provenance=provenance, budgets=output)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--ling-tokenizer", type=Path, help="Independently decode archived answers with pinned tokenizer")
    args = parser.parse_args()
    assert hash_file(ROOT / "source/official_metric.py") == SCORE_SHA
    assert hash_file(OLD_RULER / "upstream/official_metric.py") == SCORE_SHA
    data = dict(ruler_128k_kda_cd4096=ruler_quality(args.ling_tokenizer),
                speedbench_32k={model: speedbench(model) for model in ("gdn", "kda")})
    destination = ROOT / "report/historical.json"
    save(destination, data)
    quality = data["ruler_128k_kda_cd4096"]
    print(quality["historical_pairs"], "historical RULER pairs", quality["arms"], quality["first_selection_far_evidence"])
    for model, result in data["speedbench_32k"].items():
        for group in result["budgets"]:
            print(model, group["budget"], "all", group["all"]["n"], "effective", group["effective_both"]["n"],
                  "effective F/D", group["effective_both"]["decode_speedup_F_over_D"])
    print(destination)


if __name__ == "__main__":
    main()
