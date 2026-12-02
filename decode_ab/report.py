"""Summarize completed trials. Missing measurements are left empty."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import median
from select_trials import long_prefix_for


def read(path):
    return json.loads(path.read_bytes()) if path.is_file() else {}


def totals(documents, key):
    return sum(doc["compare"][key] for doc in documents)


def speeds(record):
    if not record:
        return None, None, None
    return record["median"]["reference"], record["median"]["candidate"], (record["median_paired"] - 1) * 100


NAMES={"shared_qk":"全头共享 Q/K","shared_group":"相邻两块共用 Q/K","fwht":"七轮加减",
       "fwht_guarded":"舍入边界整头回退","fwht_sparse":"舍入边界按通道重算",
       "packed":"连续存取保护区","fold_input":"预排输入","fold_full":"预排输入和输出"}


def write_report(out,rows):
    def throughput(r,c,g):
        return "—" if r is None else f"{r:.3f} → {c:.3f}（{g:+.3f}%）"
    text=["# RTX 4090 上的 GDN 与 KDA 解码优化",""]
    by_case={(r["model"],r["feature"],r["config"]):r for r in rows}
    pack=by_case.get(("kda","packed","H_row_r_16"),{})
    fast=by_case.get(("kda","fwht","H8"),{})
    if pack.get("paired_long_percent") is not None and fast.get("reference_layer_us"):
        text.extend([f"KDA 把 16 条受保护行按存储顺序读写，在 4,096 和 {pack['long_prefix']:,} 个输入 token 下，"
                     f"整模型吞吐分别提升 {pack['paired_4k_percent']:.3f}% 和 {pack['paired_long_percent']:.3f}%。"
                     f"两份留出文档逐步一致。KDA H8 用七轮加减代替原旋转后，单层吞吐达到原版的 "
                     f"{fast['reference_layer_us']/fast['candidate_layer_us']:.3f} 倍，整模型快 "
                     f"{fast['paired_4k_percent']:.3f}%，但两份留出文档都出现了不同的生成轨迹。",""])
    text.extend([
          "两版在同一张 RTX 4090 上轮流运行，使用 SGLang 0.5.19 的单请求 CUDA Graph。"
          "GDN 使用 Qwen3.5-9B 的 24 个递推层，KDA 使用 Ling-3.0-tiny 的 18 个递推层。"
          "两版沿用同一 checkpoint、校准名单、状态精度、提示和采样规则。","",
          "每个配置在两篇留出文档上分别核对 prefill、32 或 24 个同 token 解码步，并各自继续自由生成 16 步。"
          "表中“逐步一致”要求整条记录的每层 FP16 值、INT8 编码、scale、模型 logits、首选和采样 token 全部一致。"
          "固定输入共有 58 个位置，包含每篇文档的第一个模型输出。","",
          "速度单位为输出 token/s，只计稳定解码。4,096-token 前缀每项有 4 对测量，长前缀有 2 对，按 AB、BA 交替。"
          "表中列出各版吞吐的中位数，百分比取各对速度比的中位数。各对原始读数在 summary.csv。"
          "长前缀复核涵盖通过逐步核对的代表配置及 GDN 的 H8 和行列保护对照。横线表示该项没有长前缀测量。",""])
    recovery=read(out/"long_followup/accepted.json")
    if recovery:
        failed=read(out/"gdn/chunk_prefill_control.json").get("compare",{})
        failed_sizes=sorted((read(p)["timing_prefix"] for p in (out/"long_followup").glob("prefix*/exit.json")
                              if read(p).get("rc")),reverse=True)
        native_failures="、".join(f"{n:,}" for n in failed_sizes)
        failed_text=f"缩小 KV 预留后，{native_failures} 长度的原生单次预填充仍超出显存。" if failed_sizes else ""
        text.extend([f"GDN 原来预留 82,432 个 KV 位置，一次预填充 49,152 个 token 时显存不足。"
                     f"分块方案在 1,024-token 核对中最大相对 logits L2 差达到 {failed['max_relative_l2']:.3f}，已排除。"
                     f"{failed_text}"
                     f"本表采用原生单次预填充，GDN 实测 {recovery['prefix']:,} 个输入 token、"
                     f"预留 {recovery['max_total_tokens']:,} 个 KV 位置，每一对的两版相同。"
                     "KDA 长前缀为 49,152 个 token。",""])
    for model in ("gdn","kda"):
        length=long_prefix_for(out,model)
        text.extend([f"## {model.upper()} 配对结果","",
              f"| 改动 | 配置 | 逐步一致文档 | 4,096 前缀，原版 → 候选 | {length:,} 前缀，原版 → 候选 |",
              "|---|---|---:|---:|---:|"])
        for r in sorted((r for r in rows if r["model"]==model),key=lambda r:(list(NAMES).index(r["feature"]),r["config"])):
            short=throughput(r["reference_4k_tps"],r["candidate_4k_tps"],r["paired_4k_percent"])
            long=throughput(r["reference_long_tps"],r["candidate_long_tps"],r["paired_long_percent"])
            check=f"{r['exact_documents']}/{r['documents']}" if r["documents"] else "未进入整模型核对"
            text.append(f"| {NAMES[r['feature']]} | {r['config']} | {check} | {short} | {long} |")
        text.append("")
    text.extend(["## 单层递推核与整模型","",
        "下表用相同配置对照一次递推层调用的耗时和整模型解码。单层数字用 CUDA 事件测量，按 8 对重复的中位数汇总。","",
        "| 模型与配置 | 改动 | 原版 → 候选，微秒/层 | 单层加速倍数 | 整模型 4,096 前缀 |",
        "|---|---|---:|---:|---:|"])
    representative={("gdn","shared_qk","H8"),("gdn","shared_group","H8"),("gdn","packed","H_row_c_16"),
        ("kda","fwht","H8"),("kda","fwht_guarded","H8"),("kda","packed","H_row_r_16")}
    for r in rows:
        if (r["model"],r["feature"],r["config"]) not in representative or not r["candidate_layer_us"]:
            continue
        old,new=r["reference_layer_us"],r["candidate_layer_us"]
        text.append(f"| {r['model'].upper()} {r['config']} | {NAMES[r['feature']]} | {old:.3f} → {new:.3f} | "
                    f"{old/new:.3f}× | {r['paired_4k_percent']:+.3f}% |")
    text.append("")
    text.extend(["## 完整 AIME 作答","",
          "每项按对应配置历史已完成的 seed 1 题中最短的 EOS 作答选题。对照和候选重新生成，沿用原来的长度上限。"
          "两个答案均由该模型正式实验所用的 CPU 环境重新解码并用 FrozenV4 评分。样本选择偏向较短作答，结论限于列出的题。","",
          "| 模型、配置 | 改动 | 题号 | 原版答案 / 得分 | 候选答案 / 得分 | 原版 → 候选生成长度 | 作答秒数，原版 → 候选 | 首个不同 token（从 1 起） |",
          "|---|---|---|---:|---:|---:|---:|---:|"])
    for r in rows:
        a=r["answer"]
        if not a:continue
        x,y=a["reference"],a["candidate"]
        folder=out/r["model"]/"answers"/(r["feature"]+"__"+r["config"])
        seconds=[read(folder/(v+".json"))["wall_seconds"] for v in ("reference","candidate")]
        split="全部一致" if a["same_tokens"] else str(a["first_different_token"]+1)
        text.append(f"| {r['model'].upper()} {r['config']} | {NAMES[r['feature']]} | {a['id']} | "
                    f"{x['answer']} / {int(x['correct'])} | {y['answer']} / {int(y['correct'])} | "
                    f"{x['tokens']:,} → {y['tokens']:,} | {seconds[0]:.3f} → {seconds[1]:.3f} | {split} |")
    text.extend(["","## SR 在哪一步出现差异","",
          "取第一层真实预填充激活，分别核对归一化和输出投影。输出投影的单独比较在两边喂入相同的归一化结果，"
          "变换组对输入通道和投影权重列同时作同一置换。",""])
    for kind in ("gdn","kda"):
        d=read(out/kind/"sr_first_layer.json")
        if d.get("version")!=2:continue
        n=d["norm_permuted_order"];v=d["permuted_projection_given_exact_norm"]
        text.append(f"- {kind.upper()} 层 {d['layer']}，{d['tokens']} 个输入 token。"
                    f"恢复通道顺序后，归一化有 {n['changed']:,}/{n['elements']:,} 个数值变化。"
                    f"单独重排输出投影有 {v['changed']:,}/{v['elements']:,} 个数值变化，最大绝对差 {v['max_abs']:.6g}。")
    done=[r["model"].upper()+" "+r["config"]+"（"+NAMES[r["feature"]]+"）" for r in rows if r["repeatable"]]
    text.extend(["","## 默认后端的判断","",
       "本次预设的工程切换条件为两份留出轨迹完全一致、两种长度的配对中位数都提升超过 1%，"
       "且 4 对中至少 3 对、2 对中两对均更快。这是本轮采用的实用门槛。"
       +("达到该门槛的组合为"+"、".join(done)+"。" if done else "本轮各项实测均未同时达到该门槛。"),
       "","原始每步哈希、时间、样本及配置位于本目录，复现命令在项目的 decode_ab/README.md。"])
    resumed=read(out/"restored_original.json")
    if resumed:
        text.extend(["","## 正式队列恢复","",
          f"测试在已评分的题目边界占用原 KDA 显卡。恢复脚本第一次从错误的工作目录加载控制器，在启动 GPU 工作进程前报错。"
          f"从正式运行目录恢复后，已核对原后端、协议、GPU 和进程身份。"
          f"在原待运行单元 {resumed['unit']} 连续看到 {resumed['first']['tokens']:,} 和 {resumed['second']['tokens']:,} 个生成 token。"])
    (out/"解码优化实测.md").write_text("\n".join(text)+"\n",encoding="utf-8")


def collect(out):
    rows = []
    for model in ("gdn", "kda"):
        base = out / model
        cases = read(out / (model + "_preflight_v2.json"))["rows"]
        long_prefix=long_prefix_for(out,model)
        kernel = read(base / "layer_timing.json").get("rows", {})
        extra=read(base/("sparse_layer_timing.json" if model=="kda" else "grouped_layer_timing.json")).get("rows",{})
        cases.update(extra)
        kernel.update(extra)
        qualified = read(base / "selection.json").get("repeatable_gain", [])
        for pair, core in sorted(cases.items()):
            feature, label = pair.split("/")
            tag = feature + "__" + label
            data = [read(p) for p in sorted((base / "replay").glob("*/" + label + "/" + feature + ".json"))]
            direct_errors = [str(p.relative_to(out)) for p in (base / "replay").glob("*/" + label + "/" + feature + ".error.json")]
            short = read(base / "speed_4096" / (tag + ".json"))
            long = read(base / ("speed_"+str(long_prefix)) / (tag + ".json"))
            sr, sc, sg = speeds(short)
            lr, lc, lg = speeds(long)
            kt = kernel.get(pair, {}).get("timing", {})
            timings = kt.get("microseconds_per_layer", [])
            row = dict(model=model, feature=feature, config=label, layer_different_steps=core["changed_steps"],
                       documents=len(data), exact_documents=sum(d["compare"]["exact_all_positions"] for d in data),
                       fixed_positions=totals(data,"forced_positions"), changed_state_positions=totals(data,"state_differences"),
                       changed_logits_positions=totals(data,"logits_differences"), changed_top1=totals(data,"top1_differences"),
                       changed_sample=totals(data,"sampled_differences"),
                       equal_free_suffixes=sum(d["compare"]["free_tokens_equal"] for d in data),
                       first_different_fixed_step=min((d["compare"]["first"]["step"] for d in data if d["compare"]["first"]),default=None),
                       max_logit_abs=max((d["compare"]["max_logit_abs"] for d in data),default=None),
                       peak_relative_l2=max((d["compare"]["max_relative_l2"] for d in data),default=None),
                       reference_layer_us=median(a["reference"] for a in timings) if timings else None,
                       candidate_layer_us=median(a["candidate"] for a in timings) if timings else None,
                       reference_4k_tps=sr, candidate_4k_tps=sc, paired_4k_percent=sg,
                       long_prefix=long.get("prefix"), reference_long_tps=lr, candidate_long_tps=lc, paired_long_percent=lg,
                       short_pairs=short.get("paired_speedup", []), long_pairs=long.get("paired_speedup", []),
                       equal_timed_4k_logits=short.get("final_logits_same"), equal_timed_long_logits=long.get("final_logits_same"),
                       repeatable=pair in qualified, replay_errors=direct_errors,
                       answer=read(base / "answers" / tag / "comparison.json"))
            rows.append(row)
    return rows


def main(out):
    rows = collect(out)
    with (out / "summary.csv").open("w",newline="",encoding="utf-8") as dest:
        cols = [k for k in rows[0] if k != "answer"]
        writer = csv.DictWriter(dest, fieldnames=cols, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    with (out / "summary.json").open("w") as dest:
        json.dump(rows,dest,indent=2,ensure_ascii=False,allow_nan=False)
        dest.write("\n")
    write_report(out,rows)
    files = sorted(p for p in out.rglob("*.json") if p.name != "evidence_hashes.json" and "build" not in p.parts)
    hashes = {str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    (out / "evidence_hashes.json").write_text(json.dumps(hashes,sort_keys=True,indent=2) + "\n")
    print(f"{len(rows)} model/configuration/optimization combinations, {len(hashes)} JSON artifacts")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run_directory",type=Path)
    main(parser.parse_args().run_directory)
