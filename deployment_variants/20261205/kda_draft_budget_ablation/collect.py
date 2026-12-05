"""Recompute the nine-way release from timed and diagnostic request receipts."""
from array import array
from collections import Counter
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median

root=Path(__file__).resolve().parent
raw=json.loads((root/"receipts.json").read_bytes())
fixed=json.loads((root/"fixed_prompts.json").read_bytes())
protocol=json.loads((root/"historical_protocol.json").read_bytes())
names=("仅保留最近历史","原始 RIFT 动态刷新","目标引导的草稿 KV 刷新")
budgets=(2048,4096,8192)
ids=fixed["ids"]
def stats(x):
    x=list(x)
    return dict(n=len(x),median=median(x),min=min(x),max=max(x)) if x else dict(n=0)

def write_json(path,obj):
    path.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+"\n")

def jsonl(path,rows):
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+"\n")

def csv_file(path,rows):
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

def diff(a,b):
    for i,(x,y) in enumerate(zip(a,b)):
        if x!=y:
            return dict(offset=i,baseline_token=x,candidate_token=y)
    if len(a)!=len(b):
        i=min(len(a),len(b))
        return dict(offset=i,baseline_token=a[i] if len(a)>i else None,candidate_token=b[i] if len(b)>i else None)
    return None

def release_row(attempt,item,index):
    row=item["result"]
    mode=attempt["manifest"]
    checks=fixed["input_tokens"][row["id"]]
    assert row["config"]==mode["config"] and row["budget"]==mode["budget"]
    assert (row["prompt_tokens"],row["input_sha256_uint32le"])==(checks["pad"],checks["sha256"])
    outputs=row["output_ids"]
    assert len(outputs)==row["completion_tokens"] and 0<len(outputs)<=row["max_new_tokens"]
    assert row["finish"]["type"] in ("length","stop")
    assert row["finish"]["type"]!="length" or len(outputs)==row["max_new_tokens"]
    assert sha256(array("I",outputs).tobytes()).hexdigest()==row["output_sha256_uint32le"]
    assert row["proposed_tokens"]==row["rounds"]*3
    assert math.isclose(row["decode_seconds"]+row["ttft_seconds"],row["end_to_end_seconds"])
    assert math.isclose(row["decode_tok_s"],(len(outputs)-row["first_chunk_tokens"])/row["decode_seconds"])
    assert row["cached_prompt_tokens"]==0
    return dict(device=mode["gpu"],config=row["config"],policy=row["policy"],budget=row["budget"],
        recent=mode["recent"],remote=mode["remote"],request_order=index,run=attempt["key"],id=row["id"],
        prompt_tokens=row["prompt_tokens"],input_sha256_uint32le=row["input_sha256_uint32le"],
        completion_tokens=len(outputs),output_sha256_uint32le=row["output_sha256_uint32le"],
        finish_type=row["finish"]["type"],finish=json.dumps(row["finish"],separators=(",",":")),
        first_chunk_tokens=row["first_chunk_tokens"],decode_tok_s=row["decode_tok_s"],
        ttft_seconds=row["ttft_seconds"],decode_seconds=row["decode_seconds"],end_to_end_seconds=row["end_to_end_seconds"],
        rounds=row["rounds"],accepted_tokens=row["accepted_tokens"],proposed_tokens=row["proposed_tokens"],
        commit_per_round=row["commit_per_round"],accepted_per_round=row["accepted_per_round"],
        initial_refreshes=item["refresh"]["initial"],decode_refreshes=item["refresh"]["decode"],
        output_limit=row["max_new_tokens"],cached_prompt_tokens=row["cached_prompt_tokens"],
        source_result_sha256=item["source_result_sha256"],source_refresh_sha256=item["source_refresh_sha256"])

assert len(raw["attempts"])==18 and len(raw["diagnostics"])==len(raw["qualification"]["configs"])==9
assert raw["schedule"]["block1"]==raw["schedule"]["block2"][::-1] and len(set(raw["schedule"]["block1"]))==9
common=("argv","target_codec_sha256","target_hook_sha256","model_index_sha256","gpu","gpu_uuid",
        "source_sha256","draft_sha256","sglang","torch","driver","code_sha256","sampling","draft_prefill")
first=raw["attempts"][0]["manifest"]
for attempt in raw["attempts"]:
    for field in common:
        assert attempt["manifest"][field]==first[field],(attempt["key"],field)
    assert attempt["manifest"]["phase"]=="formal"
    assert len(attempt["rows"])==8
config_set={(p,b) for p in names for b in budgets}
rows=[]
index={}
for block in raw["attempts"]:
    for item in block["rows"]:
        row=release_row(block,item,len(rows)+1)
        key=(row["policy"],row["budget"],row["id"])
        assert key not in index and key[:2] in config_set
        assert row["output_limit"]==1024
        counts=item["refresh"]
        assert counts["decode"]+counts["initial"]==len(counts["events"])
        assert counts["initial"]==int(row["policy"]!=names[0])
        if row["policy"]==names[0]:
            assert counts["decode"]==0
        index[key]=(row,item["result"]["output_ids"])
        rows.append(row)
assert len(rows)==144 and set(index)=={(*c,q) for c in config_set for q in ids}

diagnostics=[]
for block in raw["diagnostics"]:
    for item in block["rows"]:
        row=release_row(block,item,len(diagnostics)+1)
        refresh=item["refresh"]
        events=[e for e in refresh["profile"] if e["phase"]=="selection"]
        assert len(events)==row["decode_refreshes"]
        n=row["completion_tokens"]
        gpu_ms=item["profile"]["kernel_ranges"]["selection"]["milliseconds"]
        host_ms=sum(e["ms_including_host_and_sync"] for e in events)
        track_ms=refresh.get("target_row_commit_ms",0)
        diagnostics.append(dict(config=row["config"],policy=row["policy"],budget=row["budget"],
            id=row["id"],output_tokens=n,finish_type=row["finish_type"],decode_refreshes=row["decode_refreshes"],
            ranking_gpu_ms=gpu_ms,ranking_host_ms_with_sync=host_ms,target_row_commit_gpu_ms=track_ms,
            ranking_gpu_ms_per_1000=1000*gpu_ms/n,ranking_host_ms_with_sync_per_1000=1000*host_ms/n,
            target_row_commit_gpu_ms_per_1000=1000*track_ms/n,ranking_gpu_ms_per_refresh=gpu_ms/len(events) if events else None,
            initial_refresh_ms=item["profile"]["kernel_ranges"]["selection_prefill"]["milliseconds"],
            profile_sha256=item["source_profile_sha256"],refresh_events=events))

comparisons=[]
for budget in budgets:
    for a,b in ((names[0],names[1]),(names[0],names[2]),(names[1],names[2])):
        comparisons.append(("same_budget",(a,budget),(b,budget)))
for policy in names:
    for budget in (2048,8192):
        comparisons.append(("same_policy",(policy,4096),(policy,budget)))
control=(names[0],4096)
for budget in budgets:
    for policy in names:
        candidate=(policy,budget)
        if candidate!=control:
            comparisons.append(("common_4096_recent_control",control,candidate))

paired=[]
pair_summaries=[]
for relationship,base,test in comparisons:
    group=[]
    for case in ids:
        a,at=index[(*base,case)]
        b,bt=index[(*test,case)]
        mismatch=diff(at,bt)
        a_decode_tokens=a["completion_tokens"]-a["first_chunk_tokens"]
        b_decode_tokens=b["completion_tokens"]-b["first_chunk_tokens"]
        tokens_per_round_ratio=(b_decode_tokens/b["rounds"])/(a_decode_tokens/a["rounds"]) if a_decode_tokens>0 else None
        round_rate_ratio=(b["rounds"]/b["decode_seconds"])/(a["rounds"]/a["decode_seconds"])
        if a_decode_tokens>0:
            assert math.isclose(tokens_per_round_ratio*round_rate_ratio,b["decode_tok_s"]/a["decode_tok_s"])
        record=dict(relationship=relationship,id=case,baseline=a["config"],candidate=b["config"],
            input_sha256_uint32le=a["input_sha256_uint32le"],same_output=mismatch is None,first_divergence=mismatch,
            decode_speedup=(b["decode_tok_s"]/a["decode_tok_s"] if a["decode_tok_s"]>0 and b["decode_tok_s"]>0 else None),
            decode_tokens_per_verify_round_ratio=tokens_per_round_ratio,
            effective_verify_round_rate_ratio=round_rate_ratio,
            ttft_speedup=a["ttft_seconds"]/b["ttft_seconds"],
            end_to_end_speedup=a["end_to_end_seconds"]/b["end_to_end_seconds"],
            delta_output_tokens=b["completion_tokens"]-a["completion_tokens"],
            delta_commit_per_round=b["commit_per_round"]-a["commit_per_round"],
            baseline_output_tokens=a["completion_tokens"],candidate_output_tokens=b["completion_tokens"],
            baseline_finish=a["finish_type"],candidate_finish=b["finish_type"],
            baseline_refreshes=a["decode_refreshes"],candidate_refreshes=b["decode_refreshes"],
            baseline_decode_tok_s=a["decode_tok_s"],candidate_decode_tok_s=b["decode_tok_s"],
            baseline_ttft_seconds=a["ttft_seconds"],candidate_ttft_seconds=b["ttft_seconds"],
            baseline_end_to_end_seconds=a["end_to_end_seconds"],candidate_end_to_end_seconds=b["end_to_end_seconds"])
        group.append(record)
    paired.extend(group)
    def summarize(group):
        return dict(pairs=len(group),**{key:stats(r[key] for r in group if r[key] is not None)
            for key in ("decode_speedup","ttft_speedup","end_to_end_speedup","delta_output_tokens",
                        "delta_commit_per_round","decode_tokens_per_verify_round_ratio","effective_verify_round_rate_ratio")})
    pair_summaries.append(dict(relationship=relationship,baseline=group[0]["baseline"],candidate=group[0]["candidate"],
        all=summarize(group),same_output=summarize([r for r in group if r["same_output"]]),
        refresh_observed=summarize([r for r in group if r["baseline_refreshes"] or r["candidate_refreshes"]])))

groups=[]
for budget in budgets:
    for policy in names:
        group=[r for r in rows if (r["policy"],r["budget"])==(policy,budget)]
        diags=[r for r in diagnostics if r["config"]==group[0]["config"]]
        groups.append(dict(config=group[0]["config"],policy=policy,budget=budget,requests=len(group),
            finishes=dict(Counter(r["finish_type"] for r in group)),
            generated=stats(r["completion_tokens"] for r in group),
            decode=stats(r["decode_tok_s"] for r in group),
            ttft=stats(r["ttft_seconds"] for r in group),
            end_to_end=stats(r["end_to_end_seconds"] for r in group),
            commits=stats(r["commit_per_round"] for r in group),
            refreshes=stats(r["decode_refreshes"] for r in group),
            no_refresh=sum(r["decode_refreshes"]==0 for r in group),
            diagnostic_gpu_refresh_ms_per_1000=stats(r["ranking_gpu_ms_per_1000"] for r in diags),
            diagnostic_host_refresh_ms_per_1000=stats(r["ranking_host_ms_with_sync_per_1000"] for r in diags),
            diagnostic_target_capture_ms_per_1000=stats(r["target_row_commit_gpu_ms_per_1000"] for r in diags)))
diagnostic_index={(r["policy"],r["budget"],r["id"]):r for r in diagnostics}
decomposition=[]
for relationship,base,test in comparisons:
    if relationship=="common_4096_recent_control":
        continue
    for case in ids:
        if (*base,case) not in diagnostic_index:
            continue
        a,b=diagnostic_index[(*base,case)],diagnostic_index[(*test,case)]
        fa,fb=index[(*base,case)][0],index[(*test,case)][0]
        ra,rb=fa["decode_tok_s"],fb["decode_tok_s"]
        decomposition.append(dict(relationship=relationship,id=case,baseline=a["config"],candidate=b["config"],
            formal_decode_ms_delta_per_1000=(1e6/rb-1e6/ra) if ra>0 and rb>0 else None,
            diagnostic_refresh_gpu_ms_delta_per_1000=b["ranking_gpu_ms_per_1000"]-a["ranking_gpu_ms_per_1000"],
            diagnostic_target_query_capture_gpu_ms_delta_per_1000=(
                b["target_row_commit_gpu_ms_per_1000"]-a["target_row_commit_gpu_ms_per_1000"]),
            formal_commit_per_round_delta=fb["commit_per_round"]-fa["commit_per_round"]))
summary=dict(groups=groups,paired=pair_summaries,decomposition=decomposition)
manifest=dict(run_id=raw["run"],successful_requests=len(rows),planned_requests=144,failures=0,
    protocol=protocol["dataset"],historical_protocol_sha256=sha256((root/"historical_protocol.json").read_bytes()).hexdigest(),
    execution={key:first[key] for key in common},inputs={case:raw["inputs"][case] for case in ids},
    schedule=raw["schedule"],measurement=dict(
        timing="Previous SPEED-Bench streamed clock. Decode from first nonempty output to completion, excludes first chunk tokens.",
        warmup="Short request plus the archived 32K warmup prompt capped at 256, on each engine. Timing starts after both requests.",
        refresh_diagnostics="Two prespecified historical prompts per configuration; separate qualification/profiling session, maximum 384 tokens, natural EOS.",
        refresh_trigger="First eligible round each 128 committed tokens; proposal suffix excluded from budget."),
    qualification_sha256=raw["qualification_sha256"],
    attempts=[dict(key=a["key"],evidence=a["evidence"],manifest=a["manifest"]) for a in raw["attempts"]])

csv_file(root/"timing.csv",rows)
jsonl(root/"paired.jsonl",paired)
jsonl(root/"refresh_diagnostic.jsonl",diagnostics)
write_json(root/"manifest.json",manifest)
write_json(root/"summary.json",summary)
write_json(root/"qualification.json",raw["qualification"])
print(f"Verified {len(rows)} requests and {len(paired)} paired comparisons.")
