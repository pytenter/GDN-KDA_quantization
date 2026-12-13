"""Render the measured fixed-depth and retrospective oracle tables."""

from argparse import ArgumentParser
from collections import Counter
import csv
from pathlib import Path
from statistics import median

from prepare import DATASETS, DEPTHS, read


def fmt(x):
    return f"{x:.3f}"


def table(lines, headings, rows):
    lines.extend(["","| "+" | ".join(headings)+" |","| "+" | ".join(["---"]*len(headings))+" |"])
    lines.extend("| "+" | ".join(map(str,row))+" |" for row in rows)
    lines.append("")


def render(root,phase):
    out = root/f"analysis-{phase}"
    data = read(out/"summary.json")
    plan = read(root/"plan.json")
    setup = read(root/"results"/phase/"manifest.json")
    with (out/"paired.csv").open() as stream:
        pairs = list(csv.DictReader(stream))
    lines = [
        "# GDN 同前缀 MTP 深度配对回放","",
        f"已核验 {data['prompts']}/{data['expected_prompts']} 道题、"
        f"{data['positions']}/{data['expected_positions']} 个前缀和 {data['timings']} 次正式轮计时。",
        "",
        f"上海租机 {setup['gpu']}，TP1、batch 1，{setup['checkpoint']}。SGLang {setup['sglang']}、"
        f"PyTorch {setup['torch']}、Triton {setup['triton']}。固定 BF16 KV、FP32 ReplaySSM、16 槽环、"
        "完整目标和草稿历史、32 路分组 Split-KV。五个送验形状实际为 4、5、6、7 和 8 个位置。",
        "",
        f"数据来自 SPEED-Bench v1.1，revision `{plan['data_revision']}`。"
        "每题用原 k=3 第一次连续贪心生成的轮边界，内部按早、中、晚取八个前缀，另取一个自然 EOS 或截断附近前缀。"
        "基线重走完整轨迹后逐题对照输出哈希与停止原因。每个分支从同一份前缀 KV、递归状态、16 槽环和草稿输入开始。"
        "在一座引擎里预先捕获各深度对应的 Graph，逐前缀重复三次，轮换并反转深度顺序。"
        "每个分支恢复状态后，从草稿提案前开始用同步墙钟计时，覆盖验证、接受、状态提交与草稿延伸。"
        "状态快照、恢复、切换形状、暖机、诊断、流式发送及本轮进入模型前的调度准备在区间外。",
        "",
        "统一参考在试验计时外使用八位置目标验证。它从相同状态验证各档实际提出的候选，"
        "只采该档有效因果前缀上的判定。正式计时保持各深度的原生查询宽度。输出提交数量取实际发出的 token，"
        "包括目标纠正或补发，按 EOS 和原 4,096 上限截断。原始接受数量和未截断输出单列。",
        "",
        "每格吞吐按累计提交量除以累计同步墙钟。离线选择以每个前缀的三次计时总量为输入，"
        "对候选深度组合最大化全组提交量除以总用时。另用两次计时选档、在第三次计时验证收益。"
        "这两个数都来自同前缀离线回放。跨前缀的自然轨迹与进入轮次的 ReplaySSM 环状态来自原 k=3。",
    ]
    for d in DATASETS:
        groups = data["by_length"][d]
        if "interior" not in groups:
            continue
        size = d[5:]+"K"
        section = groups["interior"]
        actual,ref = section["actual"],section["reference"]
        win = str(actual["winner"])
        win_ref = str(ref["winner"])
        lines.extend(["",f"## {size} 输入","",
                      f"内部前缀 {actual['prefixes']} 个，覆盖 {actual['prompts']} 道题。"
                      f"实际最强固定档 k={win}，吞吐 {fmt(actual['fixed'][win]['tok_s'])} tok/s。"
                      f"统一参考的最强固定档为 k={win_ref}，吞吐 {fmt(ref['fixed'][win_ref]['tok_s'])} tok/s。"])
        table(lines,("k","实送验位置","实际提交 token","总 wall 秒","纯解码 tok/s",
                     "ms/提交 token","参考提交 token","参考 tok/s"),[
            (k,k+1,actual["fixed"][str(k)]["tokens"],fmt(actual["fixed"][str(k)]["wall_seconds"]),
             fmt(actual["fixed"][str(k)]["tok_s"]),fmt(actual["fixed"][str(k)]["ms_per_token"]),
             ref["fixed"][str(k)]["tokens"],fmt(ref["fixed"][str(k)]["tok_s"])) for k in DEPTHS
        ] + [("逐前缀 oracle","—",actual["oracle"]["tokens"],fmt(actual["oracle"]["wall_seconds"]),
              fmt(actual["oracle"]["tok_s"]),fmt(actual["oracle"]["ms_per_token"]),ref["oracle"]["tokens"],
              fmt(ref["oracle"]["tok_s"]))])

        lower,upper = section["prompt_bootstrap"]["best_vs_runner_up_pct"]
        oracle_low,oracle_high = section["prompt_bootstrap"]["oracle_lift_pct"]
        counts = actual["oracle_counts"]
        picks = "、".join(f"k={k} {counts.get(str(k),0)} 次（{fmt(100*counts.get(str(k),0)/actual['prefixes'])}%）"
                         for k in DEPTHS)
        cross = [x["optimizer_from_other_reps_vs_best_pct"] for x in actual["repeat_rates"]]
        credible = "。固定档领先的区间跨过零时，区分两档的证据不足" if lower <= 0 <= upper else ""
        lines.extend([
            f"逐前缀 oracle 相对最强固定档提升 {fmt(actual['oracle_lift_pct'])}%，"
            f"各深度的选择为 {picks}。",
            f"按题配对 bootstrap 的固定前两档差值区间为 {fmt(lower)}% 至 {fmt(upper)}%"
            f"{credible}。oracle 增益的 95% 区间为 {fmt(oracle_low)}% 至 {fmt(oracle_high)}%。"
            f"用另外两次选深度、在保留的一次检验，提升范围为 {fmt(min(cross))}% 至 {fmt(max(cross))}%。",
            f"每题只能固定一个深度时，离线上限为 {fmt(actual['request_oracle_pct'])}%。"
            f"逐题相对全局固定档的收益中位数为 {fmt(median(actual['prompt_gains_vs_global_fixed']))}%。",
        ])
        if actual["leave_one_prompt_out"]:
            low,high = actual["leave_one_prompt_out"]
            lines.append(f"每次移除一道题，逐前缀的 oracle 增益范围为 {fmt(low)}% 至 {fmt(high)}%。")
        reverse = section["reversal"]
        lines.extend(["", f"{reverse['within']}/{reverse['prompts']} 题内部同时有浅档和深档占优的前缀。"
                      f"三次计时均维持各自方向且相差超过 1% 的题有 {reverse['within_stable_gt_1pct']} 道。"
                      f"全程只出现浅档占优的题有 {reverse['only_low']} 道，只出现深档占优的有 {reverse['only_high']} 道。"
                      "浅档取 k=3～4 的逐轮最佳，深档取 k=5～7 的逐轮最佳。以同一目标参考的提交量计算。"])

        table(lines,("加深","增加 ms/轮","参考多提交","参考持平","参考少提交","实际多提交",
                     "额外草稿获接受","同候选前缀时多提交","参考口径 tok/s 上升"),[
            (f"{r['old']} → {r['new']}",fmt(r["added_mean_ms"]),
             f"{r['reference_more']}/{r['prefixes']}",r["reference_same"],r["reference_less"],
             r["actual_more"],r["new_draft_accepted"],
             f"{r['more_given_same_prefix']}/{r['same_candidate_prefix']}",r["reference_faster"])
            for r in section["depth_changes"]
        ])
        table(lines,("覆盖","前缀","固定 k","固定 tok/s","oracle tok/s","oracle 增益","参考口径 oracle 增益"),[
            (label,a["prefixes"],a["winner"],fmt(a["fixed"][str(a["winner"])]["tok_s"]),fmt(a["oracle"]["tok_s"]),
             fmt(a["oracle_lift_pct"])+"%",fmt(r["oracle_lift_pct"])+"%")
            for key,label in (("all","全部"),("interior_exact","内部前缀且所有档三次均与参考一致"),
                              ("all_exact","含边界且所有档三次均与参考一致"),("edges","近 EOS／截断"))
            if key in groups for a,r in [(groups[key]["actual"],groups[key]["reference"])]
        ])
        table(lines,("k","内部有效轮","提交结果分叉","原始接受数量不同","首枚提交分叉"),[
            (k,rec["timings"],rec["effective_mismatches"],rec["raw_accepted_mismatches"],rec["first_token_forks"])
            for k in DEPTHS for rec in [section["actual_vs_reference"][str(k)]]
        ])
        local = [r for r in pairs if r["group"]==d and r["k"]=="3" and not r["region"].startswith("edge")]
        flush = Counter(r["ring_flush"] for r in local)
        varied = sum(r["repeat_output_stable"]!="True" for r in pairs if r["group"]==d)
        lines.append(f"内部前缀有 {flush['1']}/{len(local)} 轮从待合并状态开始。"
                     f"同一前缀同一 k 的三次实际输出不一致的单元有 {varied} 个。")
    lines.extend(["","[逐前缀 CSV](paired.csv) · [逐次计时及首处分叉](rounds.csv)"
                  " · [oracle 选档](oracle.csv) · [完整统计](summary.json)",""])
    (out/"report.md").write_text("\n".join(lines))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--phase",default="formal")
    args = p.parse_args()
    render(args.root,args.phase)
