"""Make paired results from the actual completed requests and route evidence."""

from argparse import ArgumentParser
from array import array
from hashlib import sha256
from itertools import zip_longest
from pathlib import Path
from statistics import median
import csv
import json
import math


ARMS=("FP_AR","DIRECT_AR","DIRECT_F")
COMPARISONS=(("DIRECT_F","DIRECT_AR"),("DIRECT_F","FP_AR"),("DIRECT_AR","FP_AR"))
SLOTS=("card_1","card_2")


def load(path):
    return json.loads(path.read_text())


def dump(path,data):
    path.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+"\n")


def stats(values):
    values=list(values)
    return dict(n=len(values),median=median(values),low=min(values),high=max(values)) if values else dict(n=0)


def without_spec_args(arguments):
    flags={"--speculative-algorithm","--speculative-draft-model-path","--speculative-num-steps",
           "--speculative-eagle-topk","--speculative-num-draft-tokens",
           "--speculative-accept-threshold-single","--speculative-accept-threshold-acc"}
    out=[]
    i=0
    while i<len(arguments):
        if arguments[i] in flags:
            i+=2
        else:
            out.append(arguments[i])
            i+=1
    return out


def get_card(card,fixed):
    formal=[]
    metadata={}
    for arm in ARMS:
        container=card/arm
        if not container.is_dir():
            continue
        assert (container/"exit.code").read_text().strip()=="0"
        manifest=load(container/"manifest.json")
        route=load(container/"route.json")
        assert manifest["arm"]==arm and manifest["sample_ids"]==fixed["ids"]
        assert manifest["all_inputs_verified"]==fixed["input_tokens"]
        assert manifest["dataset_revision"]==fixed["revision"] and manifest["phase"]=="formal"
        assert manifest["target_weights_dtype"]=="bfloat16"
        assert route["arm"]==arm and route["target_graph_replayed"] and route["attention_kv_dtype"]=="torch.bfloat16"
        assert route["target_attention_backend"]=="triton" and route["target_mla_history"]=="full"
        assert route["codec"]==("TritonKDAKernel" if arm=="FP_AR" else "ReadoutCheckpoint")
        assert route["nextn"]==(arm=="DIRECT_F") and route["verify_positions"]==(4 if arm=="DIRECT_F" else 0)
        if arm=="DIRECT_F":
            gate=load(card/"qual-F"/"gate.json")
            assert gate["branch_test"]["next_outputs_and_all_packed_fields_exact"]
            assert gate["verified_draft_prefill_positions"]==4096 and route["target_verify_candidates_bound"]
        metadata[arm]=dict(manifest=manifest,route=route)
        for ident in fixed["ids"]:
            r=load(container/ident/"result.json")
            spec=arm=="DIRECT_F"
            ref=fixed["input_tokens"][ident]
            assert r["arm"]==arm and r["id"]==ident and ref["sha256"]==r["input_sha256_uint32le"]
            assert r["prompt_tokens"]==ref["pad"] and r["cached_prompt_tokens"]==0
            assert r["completion_tokens"]==len(r["output_ids"])<=1024
            assert sha256(array("I",r["output_ids"]).tobytes()).hexdigest()==r["output_sha256_uint32le"]
            assert r["finish"]["type"] in ("stop","length") and r["end_to_end_seconds"]>r["ttft_seconds"]>0
            if r["finish"]["type"]=="stop":
                assert r["output_ids"][-1]==156895 and 156895 not in r["output_ids"][:-1]
            else:
                assert r["completion_tokens"]==1024 and 156895 not in r["output_ids"]
            assert math.isclose((len(r["output_ids"])-r["first_chunk_tokens"])/r["decode_seconds"],r["decode_tok_s"])
            assert (r["rounds"]>0)==spec and r["proposed_tokens"]==3*r["rounds"]
            assert r["initial_refreshes"]==(1 if spec else 0)
            assert r["decode_refreshes"]==sum(e["phase"]=="decode" for e in r["refresh_events"])
            formal.append(dict(card=card.name,gpu=manifest["gpu"],**r))
    common=[without_spec_args(m["manifest"]["argv"]) for m in metadata.values()]
    assert not common or all(c==common[0] for c in common)
    shared=("gpu_uuid","driver","target_checkpoint_index_sha256","target_model_tokenizer_sha256","sglang","torch",
            "source_sha256","previous_timing_csv_sha256")
    for key in shared:
        vals=[m["manifest"][key] for m in metadata.values()]
        assert not vals or all(v==vals[0] for v in vals),key
    if (card/"qual-F"/"gate.json").is_file():
        metadata["qualification_F"]=load(card/"qual-F"/"gate.json")
    return formal,metadata


def divergence(old,new):
    for i,(a,b) in enumerate(zip_longest(old,new)):
        if a!=b:
            return dict(offset=i,baseline_token_id=a,candidate_token_id=b)
    return None


def make_pairs(rows,fixed):
    cases={(r["card"],r["arm"],r["id"]):r for r in rows}
    assert len(cases)==len(rows)
    out=[]
    for slot in SLOTS:
        for candidate,baseline in COMPARISONS:
            for ident in fixed["ids"]:
                l=cases.get((slot,baseline,ident))
                r=cases.get((slot,candidate,ident))
                if l is None or r is None:
                    continue
                assert l["gpu"]==r["gpu"] and l["input_sha256_uint32le"]==r["input_sha256_uint32le"]
                delta=divergence(l["output_ids"],r["output_ids"])
                good=l["decode_tok_s"]>0 and r["decode_tok_s"]>0
                out.append(dict(comparison=f"{candidate}/{baseline}", card=slot,gpu=r["gpu"],id=ident,
                    input_sha256_uint32le=r["input_sha256_uint32le"], identical=delta is None,
                    first_divergence=delta,baseline_output_sha256=l["output_sha256_uint32le"],
                    candidate_output_sha256=r["output_sha256_uint32le"],
                    baseline_output_tokens=l["completion_tokens"],candidate_output_tokens=r["completion_tokens"],
                    output_token_delta=r["completion_tokens"]-l["completion_tokens"],
                    baseline_stop=l["finish"]["type"],candidate_stop=r["finish"]["type"],
                    decode_ratio=r["decode_tok_s"]/l["decode_tok_s"] if good else None,
                    ttft_ratio=l["ttft_seconds"]/r["ttft_seconds"],
                    end_to_end_ratio=l["end_to_end_seconds"]/r["end_to_end_seconds"]))
    return out


def summarize_pairs(rows):
    return dict(requests=len(rows),output_identical=sum(r["identical"] for r in rows),
                decode=stats(r["decode_ratio"] for r in rows if r["decode_ratio"] is not None),
                end_to_end=stats(r["end_to_end_ratio"] for r in rows),
                output_token_delta=stats(r["output_token_delta"] for r in rows),
                outputs_longer=sum(r["output_token_delta"]>0 for r in rows),
                outputs_shorter=sum(r["output_token_delta"]<0 for r in rows))


def render_report(root, data):
    def fmt(entry, places=3):
        if not entry["n"]:
            return "—"
        return f"{entry['median']:.{places}f} [{entry['low']:.{places}f}, {entry['high']:.{places}f}]"

    lines = [
        "# Ling-3.0-tiny · SPEED-Bench 32K 三路配对",
        "",
        f"已闭合正式请求 {data['requests']}/96。每张卡独立运行 TP1、batch=1，每组使用同一份 16 条提示及其固定输入 token。",
        "三组使用 SGLang Triton、BF16 权重、BF16 注意力 KV 和完整目标历史，实际验证了 CUDA Graph 重放。",
        "统一关闭 prefix cache，关闭 thinking，贪心生成至 EOS 或 1,024 token。解码计时从第一批输出到请求结束。分子扣除第一批 token。",
        "",
        "| 配置 | 请求 | 解码 tok/s | TTFT s | 整题 s | 输出长度 token | EOS / 长度上限 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, row in data["groups"].items():
        lines.append("| "+" | ".join([arm,str(row["n"]),fmt(row["decode_tok_s"],2),fmt(row["ttft"]),
            fmt(row["end_to_end"]),fmt(row["output_tokens"],0),f"{row['eos_stops']} / {row['length_stops']}"])+" |")
    lines += ["", "## 同卡同提示配对", "",
        "| 比较 | 设备 | 配对数 | 解码吞吐比 | 一致输出配对数 | 一致输出吞吐比 |",
        "|---|---|---:|---:|---:|---:|"]
    for pair, keys in data["paired"].items():
        for scope, row in keys.items():
            a,b=row["all"],row["same_output"]
            label = data["devices"].get(scope, "两卡合并" if scope == "combined" else scope)
            lines.append(f"| {pair} | {label} | {a['requests']} | {fmt(a['decode'])} | {b['requests']} | {fmt(b['decode'])} |")
    lines += ["",
        "每个比值先在同卡同提示上计算，再汇总中位数和观测范围。整题速度按基线耗时除候选耗时。", "",
        "| 比较 | 合并整题速度比 | 一致输出整题速度比 | 输出长度差中位数 [范围] | 候选输出更长 / 更短 |",
        "|---|---:|---:|---:|---:|"]
    for pair, keys in data["paired"].items():
        a,b=keys["combined"]["all"],keys["combined"]["same_output"]
        lines.append(f"| {pair} | {fmt(a['end_to_end'])} | {fmt(b['end_to_end'])} | "
                     f"{fmt(a['output_token_delta'],0)} | {a['outputs_longer']} / {a['outputs_shorter']} |")
    f=data["groups"]["DIRECT_F"]
    pair=data["paired"]["DIRECT_F/DIRECT_AR"]["combined"]["all"]
    if f["verify_rounds"]:
        lines += ["", f"DIRECT_F 共 {f['verify_rounds']} 个目标验证轮次，平均提交 {f['committed_per_round']:.3f} 个 token，"
            f"其中 {f['accepted_per_round']:.3f} 个来自草稿。生成中刷新共 {f['refreshes']} 次。"]
    if pair["requests"]:
        lines += ["", f"DIRECT_F 与 DIRECT_AR 的贪心输出逐 token 一致 {pair['output_identical']}/{pair['requests']}。"
            f"首处分叉、停止原因和长度在 paired.jsonl 中。"]
    if data["requests"] == 96:
        lines += ["", "## 结论", ""]
        for comparison, results in data["paired"].items():
            measured = results["combined"]["all"]["decode"]
            change = 100 * (measured["median"] - 1)
            lines.append(f"- {comparison} 的配对解码吞吐中位变化为 {change:+.1f}%。")
        lines.append("- 跨精度的整题耗时同时受生成长度影响，解读时应结合上表的长度差和逐题停止原因。")
    lines += ["", "原始计时见 timing.csv，配置和版本见 manifest.json，配对明细见 paired.jsonl。"]
    (root/"报告.md").write_text("\n".join(lines)+"\n")



def main():
    cli=ArgumentParser()
    cli.add_argument("root",type=Path)
    a=cli.parse_args()
    fixed=load(a.root/"fixed_prompts.json")
    rows=[]
    manifests={}
    for slot in SLOTS:
        results, meta=get_card(a.root/slot,fixed)
        rows.extend(results)
        manifests[slot]=meta
    profiles=[arm["manifest"] for mt in manifests.values() for key,arm in mt.items() if key in ARMS]
    for key in ("target_checkpoint_index_sha256","target_model_tokenizer_sha256","source_sha256"):
        values=[m[key] for m in profiles]
        assert not values or all(m==values[0] for m in values)
    raw_columns=("card","gpu","arm","id","input_sha256_uint32le","prompt_tokens","completion_tokens",
                 "output_sha256_uint32le","stop_reason","first_chunk_tokens","decode_tok_s","decode_seconds",
                 "ttft_seconds","end_to_end_seconds","rounds","proposed_tokens","accepted_tokens",
                 "accepted_per_round","commit_per_round","initial_refreshes","decode_refreshes")
    with (a.root/"timing.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=raw_columns,extrasaction="ignore")
        writer.writeheader()
        writer.writerows(dict(r,stop_reason=r["finish"]["type"]) for r in rows)
    pairs=make_pairs(rows,fixed)
    (a.root/"paired.jsonl").write_text("".join(json.dumps(r,allow_nan=False)+"\n" for r in pairs))
    groups={}
    for arm in ARMS:
        group=[r for r in rows if r["arm"]==arm]
        groups[arm]=dict(n=len(group),decode_tok_s=stats(r["decode_tok_s"] for r in group),
             ttft=stats(r["ttft_seconds"] for r in group),end_to_end=stats(r["end_to_end_seconds"] for r in group),
             output_tokens=stats(r["completion_tokens"] for r in group),
             eos_stops=sum(r["finish"]["type"]=="stop" for r in group),
             length_stops=sum(r["finish"]["type"]=="length" for r in group),
             refreshes=sum(r["decode_refreshes"] for r in group),
             verify_rounds=sum(r["rounds"] for r in group))
        rounds=groups[arm]["verify_rounds"]
        if rounds:
            groups[arm].update(committed_per_round=sum(r["rounds"]*r["commit_per_round"] for r in group)/rounds,
                accepted_per_round=sum(r["accepted_tokens"] for r in group)/rounds)
    summary={}
    for c,b in COMPARISONS:
        name=f"{c}/{b}"
        for scope in (*SLOTS,"combined"):
            sample=[r for r in pairs if r["comparison"]==name and (scope=="combined" or scope==r["card"])]
            summary.setdefault(name,{})[scope]=dict(all=summarize_pairs(sample),
                     same_output=summarize_pairs([r for r in sample if r["identical"]]))
    protocol = dict(
        dataset="nvidia/SPEED-Bench v1.1", split="throughput_32k/test", category="low_entropy",
        model="inclusionAI/Ling-3.0-tiny", tp=1, batch=1, context_capacity=262144,
        chunked_prefill_tokens=8192, prefix_cache=False, thinking=False,
        sampling=dict(temperature=0,top_k=1,top_p=1,seed=1,max_new_tokens=1024,eos_token_id=156895),
        direct_f=dict(draft="Ling-3.0-tiny-base layer 24 MTP",algorithm="NEXTN",draft_steps=3,
                      draft_top_k=1,verify_slots=4,draft_history_budget=4096,draft_recent_positions=2048,
                      old_block_tokens=128,refresh_every_committed_tokens=128,
                      prefill_selection="D ranking using 64 committed draft MLA queries",
                      online_refresh="accepted target layer 23 verify query, target-key ranking, logical remap"),
    )
    dump(a.root/"manifest.json",dict(fixed=fixed,configurations=manifests,protocol=protocol,
        prior_F_role="historical source and protocol only",request_count=len(rows),
        execution_order={"card_1":["FP_AR","DIRECT_AR","DIRECT_F"],"card_2":["DIRECT_F","DIRECT_AR","FP_AR"]}))
    devices={r["card"]:r["gpu"] for r in rows}
    data=dict(requests=len(rows),devices=devices,groups=groups,paired=summary)
    dump(a.root/"summary.json",data)
    render_report(a.root,data)
    print("formal rows",len(rows),"matched pairs",len(pairs))


if __name__=="__main__":
    main()
