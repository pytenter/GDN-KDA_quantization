"""Render the completed ablation report from the independently recomputed summary."""
from pathlib import Path
import json
from statistics import median

root=Path(__file__).resolve().parent
summary=json.loads((root/"summary.json").read_bytes())
groups=summary["groups"]
paired=summary["paired"]
matches=summary["decomposition"]
manifest=json.loads((root/"manifest.json").read_bytes())
qualification=json.loads((root/"qualification.json").read_bytes())
lines=[
    "# Ling-3.0-tiny 草稿 KV 预算消融结果",
    "",
    f"同一张 {manifest['execution']['gpu']} 完成 {manifest['successful_requests']}/144 条正式请求。"
    "所有组使用旧版 LeapQuant rank-4 INT8 W16、相同的 NEXTN 和标准草稿 prefill。"
    "各预算只限制草稿实际读取的历史位置。以下时间和速度均按请求统计。",
    "",
    "| 配置 | 请求 | 解码 tok/s 中位数 | TTFT 中位数（秒） | 整题中位数（秒） | 每轮提交中位数 | 生成中刷新中位数 | 提前停止 / 达到上限 | 无生成中刷新 |",
    "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
]
for row in groups:
    lines.append(f"| {row['config']} | {row['requests']} | {row['decode']['median']:.3f} | "
        f"{row['ttft']['median']:.3f} | {row['end_to_end']['median']:.3f} | "
        f"{row['commits']['median']:.3f} | {row['refreshes']['median']:.1f} | "
        f"{row['finishes'].get('stop',0)} / {row['finishes'].get('length',0)} | {row['no_refresh']} |")

def interval(x):
    if not x["n"]:
        return "无可比样本"
    return f"{x['median']:.3f}×（{x['min']:.3f}–{x['max']:.3f}）"

for relation,title in (("same_budget","同预算比较"),("same_policy","同策略比较"),
                       ("common_4096_recent_control","共同的 4,096 纯滑窗基准")):
    lines.extend(["",f"## {title}","",
                  "倍数以同卡同提示逐条计算，再取中位数及最小–最大值。时间倍数大于 1 表示耗时缩短。",
                  "",
                  "| 对照 → 待比较配置 | 解码速度倍数 | TTFT 加速倍数 | 整题加速倍数 | 输出相同 |",
                  "|---|---:|---:|---:|---:|"])
    for p in paired:
        if p["relationship"]!=relation:
            continue
        full=p["all"]
        same=p["same_output"]["pairs"]
        lines.append(f"| {p['baseline']} → {p['candidate']} | {interval(full['decode_speedup'])} | "
                     f"{interval(full['ttft_speedup'])} | {interval(full['end_to_end_speedup'])} | {same}/{full['pairs']} |")
    selected=[p for p in paired if p["relationship"]==relation and
              p["same_output"]["pairs"]!=p["all"]["pairs"]]
    if selected:
        lines.extend(["","| 输出完全相同的子集 | 请求对 | 解码速度倍数 | 整题加速倍数 |",
            "|---|---:|---:|---:|"])
        for p in selected:
            same=p["same_output"]
            lines.append(f"| {p['baseline']} → {p['candidate']} | {same['pairs']} | "
                         f"{interval(same['decode_speedup'])} | {interval(same['end_to_end_speedup'])} |")
lines.extend(["","## 独立开销诊断","",
              "每组在相同的两条提示上单独测量，最多生成 384 token。下表按实际输出 token 归一化再取中位数。"
              "带同步的刷新时间用于诊断，正式吞吐未包含该同步。",
              "",
              "| 配置 | GPU 刷新 ms/千 token | 主机计时含同步 ms/千 token | 目标 query 提交 GPU ms/千 token |",
              "|---|---:|---:|---:|"])
for row in groups:
    lines.append(f"| {row['config']} | {row['diagnostic_gpu_refresh_ms_per_1000']['median']:.3f} "
        f"| {row['diagnostic_host_refresh_ms_per_1000']['median']:.3f} "
        f"| {row['diagnostic_target_capture_ms_per_1000']['median']:.3f} |")
initial=qualification["initial_comparisons"]
unequal=[r for r in initial if not r["identical_indices"]]
lines.extend(["","## 初选一致性","",
    f"两种刷新在 {len(initial)} 个短测预算／提示组合上的初选均实际使用同一条 64-query 草稿评分路径。"
    f"逻辑位置完全一致的组合有 {len(initial)-len(unequal)} 个。"])
for r in unequal:
    lines.append(f"- {r['budget']:,} 预算，提示 `{r['id']}`。"
        f"初选重合 {r['initial_read_overlap']:,}/{r['budget']:,}，"
        f"远端重合 {r['remote_overlap']:,}/{r['budget']//2:,}。原记录保留在核验文件。")
decode=max(groups,key=lambda g:g["decode"]["median"])
whole=min(groups,key=lambda g:g["end_to_end"]["median"])
common=[p for p in paired if p["relationship"]=="common_4096_recent_control"]
d_decode=max(common,key=lambda p:p["all"]["decode_speedup"]["median"])
d_whole=max(common,key=lambda p:p["all"]["end_to_end_speedup"]["median"])
lines.extend(["","## 最快的实测配置","",
    f"- 按绝对中位数，解码最快的是 **{decode['config']}**，"
    f"{decode['decode']['median']:.3f} tok/s。整题最短的是 **{whole['config']}**，"
    f"{whole['end_to_end']['median']:.3f} 秒。",
    f"- 按同提示配对，以 4,096 纯滑窗为共同基准，解码增幅最大的候选是 **{d_decode['candidate']}**，"
    f"{interval(d_decode['all']['decode_speedup'])}。"
    f"整题加速最高的候选是 **{d_whole['candidate']}**，{interval(d_whole['all']['end_to_end_speedup'])}。"])
winner=next(p for p in paired if p["relationship"]=="same_budget" and p["candidate"]==decode["config"]
            and p["baseline"].startswith("仅保留最近历史"))
metrics=winner["all"]
pct=lambda key:100*(metrics[key]["median"]-1)
gpu_refresh=decode["diagnostic_gpu_refresh_ms_per_1000"]["median"]
gpu_commit=decode["diagnostic_target_capture_ms_per_1000"]["median"]
relative_cost=(gpu_refresh+gpu_commit)*decode["decode"]["median"]/1e4
lines.extend(["","## 每轮推进和刷新开销","",
    f"与同预算纯滑窗相比，解码最快的配置每轮提交的有效输出 token 配对中位数变化 "
    f"{pct('decode_tokens_per_verify_round_ratio'):+.2f}%，每秒验证轮次变化 "
    f"{pct('effective_verify_round_rate_ratio'):+.2f}%。逐请求来看，两项乘积等于实测解码倍数。"
    f"两次独立短测的刷新评分和目标 query 提交，分别耗费 {gpu_refresh:.3f} 和 {gpu_commit:.3f} ms/千输出 token。"
    f"合计约为正式解码时间量级的 {relative_cost:.2f}%。"
    "这里的短测开销用于判断量级，逐提示的分解与输出分叉分别保存在 summary.json 和 paired.jsonl。",
    "",
    "结果适用于这张 RTX 4090、这批提示和这套 SGLang／LeapQuant／NEXTN 设置。"])
lines+=["","[逐请求计时](timing.csv) · [配对及首处分叉](paired.jsonl) · "
          "[独立诊断](refresh_diagnostic.jsonl) · [运行清单](manifest.json) · [复现命令](README.md)",""]
(root/"report.md").write_text("\n".join(lines))
