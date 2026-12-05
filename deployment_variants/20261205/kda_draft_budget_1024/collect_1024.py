"""Verify the 1,024-run receipts and pair them with the archived same-GPU run."""
from argparse import ArgumentParser
from array import array
from collections import Counter, defaultdict
from hashlib import sha256
from math import isclose
from pathlib import Path
from statistics import median
import csv
import json
import sys

ROUTES = {
    "C": "仅保留最近历史",
    "D": "原始 RIFT 动态刷新",
    "F": "目标引导的草稿 KV 刷新",
}
GROUP_FIELDS = {
    "decode_tok_s": "decode_tok_s",
    "ttft_seconds": "ttft_seconds",
    "end_to_end_seconds": "end_to_end_seconds",
    "commit_per_round": "commit_per_round",
    "initial_refreshes": "initial_refreshes",
    "decode_refreshes": "decode_refreshes",
    "completion_tokens": "completion_tokens",
}
PAIR_FIELDS = (
    "decode_speedup",
    "ttft_speedup",
    "end_to_end_speedup",
    "commit_per_round_delta",
    "decode_refreshes_delta",
    "completion_tokens_delta",
)
IDENTITY = (
    "argv", "target_codec_sha256", "target_hook_sha256", "model_index_sha256",
    "gpu", "gpu_uuid", "source_sha256", "draft_sha256", "sglang", "torch",
    "cuda", "driver", "sampling", "draft_prefill", "prompt_format",
)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def write_lines(path, rows):
    with path.open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def stats(values):
    values = list(values)
    if not values:
        return {"n": 0}
    return dict(n=len(values), median=median(values), min=min(values), max=max(values))


def source_files(manifest):
    return {k: v for k, v in manifest["code_sha256"].items() if not k.startswith("._")}


def validate_attempts(new, old, fixed, orders, root):
    assert len(old["attempts"]) == 18 and len(new["attempts"]) == 9
    assert len(new["diagnostics"]) == 3 and len(new["qualification"]["configs"]) == 3
    gate = new["qualification"]["initial_comparisons"]
    assert len(gate) == 2 and all(row["identical_indices"] and row["initial_read_overlap"] == 1024 for row in gate)
    assert set(new["qualification"]["configs"]) == {f"{name} · 1,024 位置" for name in ROUTES.values()}
    reference = old["attempts"][0]["manifest"]
    expected_sources = source_files(new["attempts"][0]["manifest"])
    original_sources = source_files(reference)
    assert set(original_sources) == set(expected_sources)
    assert {name for name, sha in expected_sources.items() if sha != original_sources[name]} == {
        "budget.py", "qualify.py", "ranking.py"}
    assert all(digest(root / "source" / name) == value for name, value in expected_sources.items())
    for run in (old, new):
        for case, expected in fixed["input_tokens"].items():
            observed = run["inputs"][case]
            assert observed["prompt_tokens"] == expected["pad"]
            assert observed["input_sha256_uint32le"] == expected["sha256"]
        for attempt in run["attempts"]:
            manifest = attempt["manifest"]
            assert all(manifest[k] == reference[k] for k in IDENTITY), attempt["key"]
            assert manifest["phase"] == "formal"
            assert source_files(manifest) == (original_sources if run is old else expected_sources)
    schedule = defaultdict(list)
    for n, attempt in enumerate(new["attempts"]):
        stage, arm, budget = attempt["key"].split("-")
        assert stage == f"round{n // 3 + 1}" and budget == "1024"
        assert attempt["manifest"]["budget"] == 1024 and attempt["manifest"]["policy"] == ROUTES[arm]
        assert attempt["manifest"]["sample_ids"] == read(root / "jobs" / f"{stage}-{arm}.json")
        for data in attempt["rows"]:
            schedule[data["result"]["id"]].append(arm)
    assert dict(schedule) == orders
    return reference, expected_sources, original_sources


def unpack(run, attempt, entry, q, offset):
    result = entry["result"]
    refresh = entry["refresh"]
    source = attempt["manifest"]
    case = result["id"]
    ids = result["output_ids"]
    digest_ids = sha256(array("I", ids).tobytes()).hexdigest()
    assert digest_ids == result["output_sha256_uint32le"]
    assert len(ids) == result["completion_tokens"] and 0 < len(ids) <= result["max_new_tokens"]
    assert q["input_sha256_uint32le"] == result["input_sha256_uint32le"]
    assert q["prompt_tokens"] == result["prompt_tokens"]
    assert result["config"] == source["config"] and result["budget"] == source["budget"]
    eos = source["sampling"]["eos"]
    stop = result["finish"]
    assert eos not in ids[:-1]
    if stop["type"] == "stop":
        assert ids[-1] == eos and stop["matched"] == eos
    else:
        assert stop["type"] == "length" and len(ids) == result["max_new_tokens"] and ids[-1] != eos
    assert result["cached_prompt_tokens"] == 0 and result["rounds"] > 0
    assert result["proposed_tokens"] == result["rounds"] * 3
    assert isclose(result["end_to_end_seconds"], result["decode_seconds"] + result["ttft_seconds"])
    assert isclose(result["decode_tok_s"], (len(ids) - result["first_chunk_tokens"]) / result["decode_seconds"])
    frames = result["physical"]
    assert frames["graph"] and frames["leapquant_rank"] == 4 and frames["window"] == 16
    assert not frames["native_dense"] and frames["target_split_kv_layers"] == [3, 7, 11, 15, 19, 23]
    assert refresh["initial"] + refresh["decode"] == len(refresh["events"])
    assert refresh["initial"] == int(source["remote"] > 0)
    if not source["remote"]:
        assert not refresh["decode"]
    row = dict(run_id=run["run"], attempt=attempt["key"], request_order=offset,
        gpu=source["gpu"], config=result["config"], policy=result["policy"], budget=result["budget"],
        recent=source["recent"], remote=source["remote"], id=case, status="ok",
        prompt_tokens=result["prompt_tokens"], input_sha256_uint32le=result["input_sha256_uint32le"],
        completion_tokens=len(ids), output_sha256_uint32le=digest_ids, finish_type=stop["type"],
        finish=json.dumps(stop, separators=(",", ":")), output_limit=result["max_new_tokens"],
        first_chunk_tokens=result["first_chunk_tokens"], decode_tok_s=result["decode_tok_s"],
        ttft_seconds=result["ttft_seconds"], decode_seconds=result["decode_seconds"],
        end_to_end_seconds=result["end_to_end_seconds"], rounds=result["rounds"],
        commit_per_round=result["commit_per_round"], accepted_tokens=result["accepted_tokens"],
        accepted_per_round=result["accepted_per_round"], initial_refreshes=refresh["initial"],
        decode_refreshes=refresh["decode"], source_result_sha256=entry["source_result_sha256"],
        source_refresh_sha256=entry["source_refresh_sha256"])
    return row, ids


def compare(baseline, candidate, relationship):
    a, a_tokens = baseline
    b, b_tokens = candidate
    assert a["id"] == b["id"] and a["input_sha256_uint32le"] == b["input_sha256_uint32le"]
    divergence = next((i for i, (x, y) in enumerate(zip(a_tokens,b_tokens)) if x != y), None)
    length_only = divergence is None and len(a_tokens) != len(b_tokens)
    if length_only:
        divergence = min(len(a_tokens),len(b_tokens))
    assert (divergence is None) == (a["output_sha256_uint32le"] == b["output_sha256_uint32le"])
    dynamic_counts = [u["decode_refreshes"] for u in (a,b) if u["remote"]]
    return dict(relationship=relationship,id=a["id"], baseline=a["config"],candidate=b["config"],
        baseline_run_id=a["run_id"],candidate_run_id=b["run_id"],
        input_sha256_uint32le=a["input_sha256_uint32le"], same_output=divergence is None,
        first_divergence=None if divergence is None else dict(offset=divergence,length_only=length_only),
        baseline_output_sha256=a["output_sha256_uint32le"],candidate_output_sha256=b["output_sha256_uint32le"],
        baseline_output_tokens=a["completion_tokens"],candidate_output_tokens=b["completion_tokens"],
        baseline_finish=a["finish_type"],candidate_finish=b["finish_type"],
        baseline_decode_refreshes=a["decode_refreshes"],candidate_decode_refreshes=b["decode_refreshes"],
        all_enabled_refreshed=bool(dynamic_counts) and all(n>0 for n in dynamic_counts),
        decode_speedup=b["decode_tok_s"]/a["decode_tok_s"] if a["decode_tok_s"]>0 and b["decode_tok_s"]>0 else None,
        ttft_speedup=a["ttft_seconds"]/b["ttft_seconds"],
        end_to_end_speedup=a["end_to_end_seconds"]/b["end_to_end_seconds"],
        commit_per_round_delta=b["commit_per_round"]-a["commit_per_round"],
        decode_refreshes_delta=b["decode_refreshes"]-a["decode_refreshes"],
        completion_tokens_delta=b["completion_tokens"]-a["completion_tokens"])


def summarize_pairs(rows):
    by_config = defaultdict(list)
    for row in rows:
        by_config[(row["baseline"],row["candidate"])].append(row)
    summaries = []
    for (a,b), group in by_config.items():
        filters = {
            "all": group,
            "identical_output": [r for r in group if r["same_output"]],
            "generated_refresh": [r for r in group if r["all_enabled_refreshed"]],
        }
        for label, sample in filters.items():
            fields = {key:stats(r[key] for r in sample if r[key] is not None) for key in PAIR_FIELDS}
            summaries.append(dict(baseline=a,candidate=b,subset=label,matched=len(sample),
                                  identical=sum(r["same_output"] for r in sample),**fields))
    return summaries


def make_diagnostic(run, entry, attempt):
    row, _ = unpack(run,attempt,entry,run["inputs"][entry["result"]["id"]],0)
    prof = entry["profile"]["kernel_ranges"]["selection"]
    warm = entry["profile"]["kernel_ranges"]["selection_prefill"]
    detail = entry["refresh"]
    events = [ev for ev in detail["profile"] if ev["phase"]=="selection"]
    assert row["decode_refreshes"] == prof["calls"] == len(events)
    assert row["initial_refreshes"] == warm["calls"]
    count = row["completion_tokens"]
    track = detail.get("target_row_commit_ms",0)
    return dict(run_id=run["run"],config=row["config"],id=row["id"],finish_type=row["finish_type"],
        output_tokens=count,initial_refreshes=warm["calls"],decode_refreshes=prof["calls"],
        initial_gpu_ms=warm["milliseconds"],decode_refresh_gpu_ms=prof["milliseconds"],
        decode_refresh_gpu_ms_per_call=prof["milliseconds"]/len(events) if events else None,
        decode_refresh_gpu_ms_per_1000=1000*prof["milliseconds"]/count,
        target_query_commit_gpu_ms=track,target_query_commit_gpu_ms_per_1000=1000*track/count,
        decode_refresh_host_ms_per_1000=1000*sum(e["ms_including_host_and_sync"] for e in events)/count,
        source_profile_sha256=entry["source_profile_sha256"],events=events)


def main():
    parser = ArgumentParser()
    parser.add_argument("previous",type=Path,help="previous nine-configuration run directory")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    prev = args.previous.resolve()
    assert sys.byteorder == "little" and array("I").itemsize == 4
    fixed = read(root / "fixed_prompts.json")
    orders = read(root / "jobs" / "prompt-orders.json")
    old, new = read(prev / "receipts.json"), read(root / "receipts.json")
    reference, new_sources, old_sources = validate_attempts(new,old,fixed,orders,root)
    old_rows_path = prev / "timing.csv"
    with old_rows_path.open(newline="") as stream:
        old_timing = {(r["config"],r["id"]):r for r in csv.DictReader(stream)}
    pairs = {}
    all_rows, new_rows = [], []
    for run in (old,new):
        order = 0
        for attempt in run["attempts"]:
            for entry in attempt["rows"]:
                order += 1
                case = entry["result"]["id"]
                row, ids = unpack(run,attempt,entry,run["inputs"][case],order)
                key = row["policy"],row["budget"],case
                assert key not in pairs and row["output_limit"] == 1024 and case in fixed["ids"]
                if run is old:
                    archival = old_timing[row["config"],case]
                    for field in ("source_result_sha256","source_refresh_sha256","input_sha256_uint32le",
                                  "output_sha256_uint32le","finish_type"):
                        assert archival[field] == row[field]
                    for field in (*GROUP_FIELDS.values(),"prompt_tokens","rounds"):
                        assert float(archival[field]) == row[field]
                else:
                    new_rows.append(row)
                pairs[key] = row, ids
                all_rows.append(row)
        assert order == (144 if run is old else 48)
    assert len(old_timing) == 144 and len(new_rows) == 48 and len(pairs) == 192
    key_set = {(name,budget,case) for name in ROUTES.values()
               for budget in (1024,2048,4096,8192) for case in fixed["ids"]}
    assert set(pairs) == key_set

    comparisons = []
    for policy in ROUTES.values():
        for old_budget in (2048,4096,8192):
            for old_policy in ROUTES.values():
                for case in fixed["ids"]:
                    row = compare(pairs[old_policy,old_budget,case],pairs[policy,1024,case],
                                  "same_policy_cross_budget" if old_policy==policy else "archived_cross_budget")
                    comparisons.append(row)
    for a,b in (("C","D"),("C","F"),("D","F")):
        for case in fixed["ids"]:
            comparisons.append(compare(pairs[ROUTES[a],1024,case],pairs[ROUTES[b],1024,case],"same_budget_1024"))
    assert len(comparisons) == 480

    diagnostics = [make_diagnostic(run,entry,attempt) for run in (old,new)
                   for attempt in run["diagnostics"] for entry in attempt["rows"]]
    assert len(diagnostics) == 24
    groups = []
    for budget in (1024,2048,4096,8192):
        for policy in ROUTES.values():
            sample = [pairs[policy,budget,case][0] for case in fixed["ids"]]
            group = dict(config=sample[0]["config"],policy=policy,budget=budget,requests=len(sample),
                source_run_id=sample[0]["run_id"],finishes=Counter(r["finish_type"] for r in sample),
                no_decode_refresh=sum(r["decode_refreshes"]==0 for r in sample))
            group.update({name:stats(row[field] for row in sample) for name,field in GROUP_FIELDS.items()})
            diag = [row for row in diagnostics if row["config"]==group["config"]]
            assert len(diag) == 2
            for name in ("initial_gpu_ms","decode_refresh_gpu_ms_per_call","decode_refresh_gpu_ms_per_1000",
                         "target_query_commit_gpu_ms_per_1000"):
                group[name] = stats(r[name] for r in diag if r[name] is not None)
            groups.append(group)
    summary = dict(run_id=new["run"],new_requests=len(new_rows),previous_requests=len(old_timing),
                   run_failures=0,groups=groups,paired=summarize_pairs(comparisons))
    manifest = dict(run_id=new["run"],new_requests=48,prior_requests=144,
        prior_run_id=old["run"],prior_timing_sha256=digest(old_rows_path),
        prior_receipts_sha256=digest(prev / "receipts.json"),new_receipts_sha256=digest(root / "receipts.json"),
        prior_public_commit="abb44138a4405069efcba4b5d8c93852511838bc",
        dataset=read(root/"historical_protocol.json")["dataset"],inputs=new["inputs"],
        same_card_and_execution={name:reference[name] for name in IDENTITY},
        prior_effective_sources=old_sources,current_effective_sources=new_sources,
        per_prompt_order=orders,engine_order=new["schedule"],
        qualification_sha256=new["qualification_sha256"],
        controls=dict(physical_model_history="full",draft_budget_excludes_proposal_positions=True,
            recent_and_old_fraction="50/50",old_block_tokens=128,
            old_block_boundary_1024="rank complete blocks only; unchanged full-history score normalizer",
            refresh_every_committed_tokens=128,
            initial_ranking_observers=64,target_w16=True,timing="streamed output clock; first chunk excluded from decode",
            diagnostics="two prespecified original prompts per group; natural EOS, cap 384; separate synchronization"),
        attempts=[{key:value for key,value in a.items() if key!="rows"} for a in new["attempts"]])
    write_csv(root/"timing.csv",new_rows)
    write_csv(root/"timing_combined.csv",all_rows)
    write_lines(root/"timing.jsonl",new_rows)
    write_lines(root/"paired.jsonl",comparisons)
    write_lines(root/"refresh_diagnostic.jsonl",diagnostics)
    write(root/"qualification.json",new["qualification"])
    write(root/"manifest.json",manifest)
    write(root/"summary.json",summary)
    print(f"Verified {len(new_rows)} new and {len(old_timing)} archived requests, {len(comparisons)} same-device pairs.")


if __name__ == "__main__":
    main()
