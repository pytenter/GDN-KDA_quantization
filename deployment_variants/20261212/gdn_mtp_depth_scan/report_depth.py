"""Render the fixed-depth benchmark and its paired-request evidence."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
from pathlib import Path
from statistics import median

from summarize import DATASETS, read


def num(value):
    return f"{value:.3f}" if value is not None else "—"


def table(lines, header, rows):
    lines.extend(["", "| " + " | ".join(header) + " |", "| " + " | ".join(["---"] * len(header)) + " |"])
    for row in rows:
        lines.append("| " + " | ".join(map(str,row)) + " |")


def report(root):
    out = root/"analysis"
    data = read(out/"summary.json")
    winners = read(out/"winners.json")
    with (out/"positions.csv").open() as fd:
        accepted = list(csv.DictReader(fd))
    with (out/"paired.csv").open() as fd:
        pairs = list(csv.DictReader(fd))
    with (out/"requests.csv").open() as fd:
        requests = list(csv.DictReader(fd))
    lines = [
        "# Qwen3.5-9B 固定 MTP 草稿深度扫描", "",
        "上海租机普通 RTX 4090，TP1、batch 1。每档使用同一个 Qwen3.5-9B、完整目标历史、完整草稿历史和 BF16 KV。投机组固定 FP32 ReplaySSM 与目标及草稿延伸 32 路分组 Split-KV。k=0 使用普通 FP32 GDN 递归。", "",
        "SPEED-Bench v1.1 两档各 16 条冻结提示。每组用原来的无思考贪心、自然 EOS 和 4,096-token 上限跑三次。纯解码从首包输出之后计时，分子为后续实际输出数，表中汇总使用总 token 数除以总计时。整轮 wall 时间来自实际提交的调度器轮次。GPU 分项用各档前四条固定提示另跑一遍，目标验证项包含验证例程内的接受和状态提交。",
    ]
    formal_coverage = sum(r["requests"] for r in data["results"])
    expected = sum(432 if data["decisions"][d]["action"] == "expand" else 288 for d in DATASETS)
    lines.extend(["", f"主表已接纳 {formal_coverage}/{expected} 条正式请求。"])
    for d in DATASETS:
        rows = [r for r in data["results"] if r["dataset"]==d]
        if not rows:
            continue
        lines.extend(["", f"## {d[5:]}K", ""])
        best = max(rows,key=lambda x:x["tok_s"])
        relative = f"，相对 k=3 为 {best['delta_vs_3_pct']:+.3f}%" if "delta_vs_3_pct" in best else ""
        lines.append(f"实测峰值为 **k={best['k']}、{num(best['tok_s'])} tok/s**{relative}。")
        prompt_lengths = [int(r["prompt_tokens"]) for r in requests if r["dataset"]==d]
        lines.append(f"模板后的实际输入为 {min(prompt_lengths):,}–{max(prompt_lengths):,} token。")
        table(lines, ("k","有效送验位","ReplaySSM 槽","请求数","纯解码 tok/s","wall ms/轮",
                      "提交 token/轮","接受草稿/轮","相对 k=3","输出 token 均值","EOS / 达上限"), [
            (r["k"],r["actual_verify_width"],r["physical_ring"] or "—",r["requests"],num(r["tok_s"]),
             num(r["wall_ms_per_round"]),num(r["submit_per_round"]),num(r["accept_per_round"]),
             f'{r["delta_vs_3_pct"]:+.3f}%' if "delta_vs_3_pct" in r else "—",num(r["output_mean"]),
             f'{r["finish"].get("stop",0)} / {r["finish"].get("length",0)}')
            for r in rows
        ])
        local = [x for x in winners if x["dataset"]==d]
        count = Counter(x["best"] for x in local)
        near = sum(x["best_over_second"] is not None and x["best_over_second"] < 1.01 for x in local)
        wins = "、".join(f"k={k} 在 {n} 题最快" for k,n in sorted(count.items()))
        lines.extend(["", f"逐题取三次吞吐中位数。{wins}。{near}/{len(local)} 题的最快和次快相差不足 1%。"])
        local_pairs = [p for p in pairs if p["dataset"]==d]
        scores = {(p["input_id"],p["repeat"],int(p["k"])):float(p["tok_s"]) for p in local_pairs}
        stable_winners = Counter(
            p["best"] for p in local
            if all(max(p["median_tok_s"], key=lambda k:scores[p["input_id"],str(i),int(k)]) == str(p["best"])
                   for i in range(3))
        )
        stable = "、".join(f"k={k} 有 {n} 题" for k,n in sorted(stable_winners.items()))
        if stable:
            lines.append(f"三次均由同一档胜出的有 {sum(stable_winners.values())}/{len(local)} 题，其中 {stable}。")
        per_prompt = defaultdict(list)
        same_outputs = defaultdict(list)
        for p in local_pairs:
            k, key = int(p["k"]), (p["input_id"], p["repeat"])
            if k == 3 or scores.get(key + (3,), 0) <= 0:
                continue
            ratio = scores[key + (k,)] / scores[key + (3,)]
            per_prompt[k, p["input_id"]].append(ratio)
            if not p["fork_vs_k3"]:
                same_outputs[k].append(ratio)
        if per_prompt:
            paired_rows = []
            for k in sorted({k for k,_ in per_prompt}):
                values = [median(x) for (depth,_),x in per_prompt.items() if depth == k]
                same = same_outputs[k]
                paired_rows.append((k,f"{sum(x>1 for x in values)}/{len(values)}",num(median(values)),
                                    f"{num(min(values))}–{num(max(values))}",len(same),
                                    num(median(same)) if same else "—"))
            lines.extend(["", "同题同轮先求相对 k=3 的吞吐比，再对每题三轮取中位数。输出一致子集按逐次请求汇总。"])
            table(lines, ("k","比 k=3 快的题","逐题比值中位数","逐题范围","输出一致请求数","一致子集比值中位数"),
                  paired_rows)
        pp = [p for p in pairs if p["dataset"]==d and p["k"]=="6"]
        lower = {(p["input_id"],p["repeat"]):float(p["tok_s"]) for p in pairs
                 if p["dataset"]==d and p["k"]=="4"}
        by_prompt = {}
        for p in pp:
            key = p["input_id"], p["repeat"]
            if key in lower and lower[key] > 0:
                by_prompt.setdefault(key[0], []).append(float(p["tok_s"])/lower[key])
        if by_prompt:
            faster = sum(median(x)>1 for x in by_prompt.values())
            stable6 = sum(min(x)>1 for x in by_prompt.values())
            stable4 = sum(max(x)<1 for x in by_prompt.values())
            lines.append(f"k=6 相对 k=4 在 {faster}/{len(by_prompt)} 题的配对中位数更高。"
                         f"三次方向一致地支持 k=6 和 k=4 的分别有 {stable6} 和 {stable4} 题。")
        diag = [r for r in rows if "gpu_ms" in r]
        if diag:
            table(lines, ("k","诊断轮","提案 GPU ms/轮","目标验证 GPU ms/轮","草稿延伸 GPU ms/轮","普通解码 GPU ms/轮"), [
                (r["k"],r["gpu_profile_rounds"],*(num(r["gpu_ms"].get(name)) for name in
                                                ("propose","verify","draft_extend","ordinary"))) for r in diag
            ])
            timing = {r["k"]:r for r in diag}
            transitions = [(3,4),(4,6)]
            if best["k"] not in {3,4,6}:
                transitions.append((6,best["k"]))
            for before,after in transitions:
                if before not in timing or after not in timing:
                    continue
                a,b = timing[before], timing[after]
                delta = {name:b["gpu_ms"][name]-a["gpu_ms"][name]
                         for name in ("propose","verify","draft_extend")}
                lines.extend(["", f"k={before} 到 k={after}，每轮提交 {num(a['submit_per_round'])} → "
                              f"{num(b['submit_per_round'])}。提案、目标验证和草稿延伸的 GPU 时间"
                              f"分别变化 {delta['propose']:+.3f}、{delta['verify']:+.3f}、"
                              f"{delta['draft_extend']:+.3f} ms/轮。"])
        if any(r["physical_ring"] == 32 for r in rows):
            lines.extend(["", "k=8 的九位置验证使用 32 槽环，同表的其余投机档使用 16 槽环。"])
        dec = data["decisions"][d]
        if dec["ratios"]:
            values = "、".join(f"{x:.3f}×" for x in dec["ratios"])
            lines.extend(["", f"k=6 / k=4 各轮整批吞吐比为 {values}。补测判定为 `{dec['action']}`。"])

    lines.extend(["", "## 逐位置接受", "",
                  "有效轮为真正提交输出的目标验证轮。到达分母为至少接受前一位置的轮数。"
                  "接受数取验证器的原始决定，提交量按实际输出计。遇到 EOS 时，同轮验证过的尾部位置仍计入接受统计，"
                  "EOS 之后被裁掉的 token 不进入吞吐或提交量。"])
    table(lines, ("输入","k","草稿位置","累计接受 / 有效轮","累计接受率","累计接受 / 到达","条件接受率"), [
        (r["dataset"][5:]+"K",r["k"],r["j"],f"{r['hits']} / {r['eligible_rounds']}",
         f'{100*float(r["unconditional"]):.3f}%',f"{r['hits']} / {r['through_prior']}",
         (f'{100*float(r["conditional"]):.3f}%' if r["conditional"] else "—"))
        for r in accepted
    ])
    lines.extend(["", "## 正确性与执行记录", ""])
    for k, q in sorted(data["probes"].items(), key=lambda pair:int(pair[0])):
        if k=="0":
            continue
        fixed=q["probes"]["fixed-speed8"]
        text = f"k={k} 固定链核验覆盖 {fixed['compared_logits_rows']} 个共享 logits 行、{fixed['ring_folds']} 轮 checkpoint 合并。"
        for d in DATASETS:
            p=q["probes"][f"natural-{d}"]
            pos=p["first_output_fork"]
            logits=p["first_fork_logits"]
            if pos and logits and "native" in logits:
                text += (f" {d[5:]}K 首处分叉为第 {pos} token，"
                         f"原生和投机的 top-1/top-2 分差为 {logits['native']['margin']:.3f} / "
                         f"{logits['target']['margin']:.3f}。")
            elif pos:
                text += f" {d[5:]}K 首处分叉为第 {pos} token。"
            else:
                text += f" {d[5:]}K 的共同短测长度内输出一致。"
        lines.extend([text,""])
    if data["missing"]:
        lines.extend(["", "缺测与保留的运行退出记录"])
        for item in data["missing"]:
            lines.append(f"- `{item['run']}` 实际退出码 {item['exit']}，详见 `logs/{item['run']}.log`。")
    lines.extend(["", "[逐请求计时](requests.csv) · [逐轮重复计时](repeats.csv) · [逐样本配对](paired.csv)"
                  " · [逐位置接受](positions.csv) · [汇总和数值证据](summary.json) · [逐题峰值](winners.json)"
                  " · [固定候选共享 logits](shared-logits.json)", ""])
    (out/"report.md").write_text("\n".join(lines))


if __name__ == "__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    report(p.parse_args().root)
