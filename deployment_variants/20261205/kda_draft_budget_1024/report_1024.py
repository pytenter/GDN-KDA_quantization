"""Render the new one-card ablation and its comparisons with the archived run."""
from collections import Counter
from pathlib import Path
import csv
import json


ROOT = Path(__file__).resolve().parent
summary = json.loads((ROOT / "summary.json").read_bytes())
qualified = json.loads((ROOT / "qualification.json").read_bytes())
lookup = {(r["baseline"],r["candidate"],r["subset"]):r for r in summary["paired"]}
groups = summary["groups"]
f = "目标引导的草稿 KV 刷新 · 1,024 位置"
controls = ("目标引导的草稿 KV 刷新 · 2,048 位置",
            "仅保留最近历史 · 1,024 位置","原始 RIFT 动态刷新 · 1,024 位置")


def median_at(row, key, digits=3):
    data = row[key]
    return f"{data['median']:.{digits}f}" if data["n"] else "—"


def ratio(row, field):
    num = row[field]
    if not num["n"]:
        return "—"
    return f"{num['median']:.3f}×（{num['min']:.3f}–{num['max']:.3f}）"


with (ROOT / "timing.csv").open(newline="") as stream:
    fresh = list(csv.DictReader(stream))
stop = Counter(row["finish_type"] for row in fresh)
lines = [
    "# Ling-3.0-tiny · 1,024 草稿 KV 预算补测","",
    f"同一张 RTX 4090 完成 {len(fresh)} 条新增请求，复用上一轮 144 条原始计时。"
    f"新增请求中 {stop['stop']} 条 EOS，{stop['length']} 条达到生成上限，{summary['run_failures']} 条失败。",
    "",
    "模型、MTP、旧版 LeapQuant rank-4 INT8 W16、目标完整历史和 CUDA Graph 与上一轮一致。"
    "三轮预先安排每题的三组先后，所有提示及正式参数按原始记录核验。",
    "",
    f"{len(qualified['initial_comparisons'])} 道固定短测里，原始 RIFT 与目标引导组的 1,024 个初选逻辑位置完全一致。"
    "实际草稿 attention 读取和目标 query 均经独立诊断核对。"
    "1,024 的远端候选只含完整旧块，每次选 4 块。历史预算继续使用原尾块补齐规则。",
    "",
    "## 十二组预算结果","",
    "表内数值为中位数。生成中刷新次数取正式请求。刷新耗时取两条独立诊断，正式计时包含实际刷新且关闭诊断同步。",
    "",
    "| 配置 | 解码 tok/s | TTFT（秒） | 整题（秒） | 每轮提交 | 生成中刷新次数 | 刷新 GPU ms/次 |",
    "|---|---:|---:|---:|---:|---:|---:|",
]
for group in groups:
    metrics = ("decode_tok_s","ttft_seconds","end_to_end_seconds","commit_per_round",
               "decode_refreshes","decode_refresh_gpu_ms_per_call")
    lines.append("| " + " | ".join([group["config"]] + [
        median_at(group,key,1 if key=="decode_refreshes" else 3) for key in metrics]) + " |")
lines.extend(["","## 目标引导 1,024 的逐题配对","",
    "速度倍数大于 1 表示候选解码更快。时间倍数大于 1 表示候选耗时更短。"
    "触发刷新子集要求配对中每个启用了刷新的配置都确实发生过生成中刷新。",
    "",
    "| 对照配置 | 样本范围 | 对数 | 输出相同 | 解码倍数 | TTFT 加速倍数 | 整题加速倍数 |",
    "|---|---|---:|---:|---:|---:|---:|"])
for baseline in controls:
    for subset,title in (("all","全样本"),("identical_output","输出一致"),("generated_refresh","触发刷新")):
        row = lookup[baseline,f,subset]
        lines.append(f"| {baseline} | {title} | {row['matched']} | {row['identical']} | "
                     f"{ratio(row,'decode_speedup')} | {ratio(row,'ttft_speedup')} | "
                     f"{ratio(row,'end_to_end_speedup')} |")
lines.extend(["","## 刷新成本和输出差异","",
    "| 1,024 配置 | 有生成中刷新的请求 | GPU 刷新 ms/千输出 token | 目标 query 提交 GPU ms/千输出 token |",
    "|---|---:|---:|---:|"])
for row in groups[:3]:
    lines.append(f"| {row['config']} | {row['requests']-row['no_decode_refresh']}/{row['requests']} | "
                 f"{median_at(row,'decode_refresh_gpu_ms_per_1000')} | "
                 f"{median_at(row,'target_query_commit_gpu_ms_per_1000')} |")
for baseline in controls:
    all_ = lookup[baseline,f,"all"]
    lines.append(f"\n- 相对「{baseline}」，目标引导 1,024 的每轮提交配对差值中位数为 "
                 f"{all_['commit_per_round_delta']['median']:+.3f} token。"
                 f"输出分叉 {all_['matched']-all_['identical']}/{all_['matched']} 条。")
lines.extend(["",
    "上述对比使用同卡同提示的单次正式计时。区间表示 16 道提示的配对范围。"
    "本轮结论限于单请求 RTX 4090 的 SPEED-Bench 32K 工作负载。",
    "",
    "[新增计时](timing.csv) · [合并计时](timing_combined.csv) · [所有逐题配对](paired.jsonl) · "
    "[独立诊断](refresh_diagnostic.jsonl) · [运行清单](manifest.json) · [复现与复算](README.md)",""])
(ROOT/"report.md").write_text("\n".join(lines))
