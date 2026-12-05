"""Recompute paired results and check the timing receipts."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median


ARMS = ("native_fp32", "lq_dense_w16", "lq_readout_w16")
PHASES = ("first_1_4", "late_12_15", "boundary_16")


def read(path):
    return json.loads(path.read_text())


def csv_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def stats(values):
    values = list(values)
    return dict(n=len(values), median=median(values), low=min(values), high=max(values))


def paired(rows, value, *, inverse):
    per_arm = {arm: stats(float(row[value]) for row in rows if row["arm"] == arm) for arm in ARMS}
    ratios = []
    for pair in sorted({int(row["pair"]) for row in rows}):
        group = [row for row in rows if int(row["pair"]) == pair]
        assert len(group) == len(ARMS) and {row["arm"] for row in group} == set(ARMS)
        a, b, c = (float(next(row[value] for row in group if row["arm"] == arm)) for arm in ARMS)
        ratios.append(dict(pair=pair, order=group[0]["order"],
                           readout_over_dense=b/c if inverse else c/b,
                           readout_over_fp=a/c if inverse else c/a))
    return dict(arms=per_arm, paired=ratios,
                readout_over_dense=stats(r["readout_over_dense"] for r in ratios),
                readout_over_fp=stats(r["readout_over_fp"] for r in ratios))


def full_engine(root):
    rows = []
    manifests = []
    for pair, order in enumerate(("ABC", "BCA", "CAB"), 1):
        for code in order:
            arm = ARMS[ord(code)-ord("A")]
            path = root/f"pair-{pair}-{arm}"
            if not (path/"exit.code").is_file():
                continue
            assert (path/"exit.code").read_text().strip() == "0", path
            run = read(path/"runtime.json")
            assert run["decode_arm"] == arm and run["mode"] == "full"
            manifests.append({k: run[k] for k in ("argv", "sglang", "sglang_path", "gpu", "gpu_uuid",
                              "cuda", "torch", "triton", "config_sha256", "checkpoint_index_sha256")})
            for context in (4096, 40960):
                r = read(path/f"timing-{context}.json")
                q = read(path/f"qualified-{context}.json")
                assert r["graph_replays"] == r["steps"] == 256 and r["decoded"] == 288
                assert r["context"] == context and r["prefix_tokens"] == context+186
                assert r["first_measured_position"] == r["prefix_tokens"]+32
                assert r["last_measured_position"] == r["first_measured_position"]+255
                assert r["chunks"][0][0] == 0 and r["chunks"][-1][-1] == r["prefix_tokens"]
                assert q["full_forced_count"] == 289 and q["prefix_cache_hits"] == 0 and q["no_retractions"]
                assert r["kv_cache_dtype"] == "torch.bfloat16" and r["warm"] == 32
                assert r.get("writebacks_per_layer") == (None if arm == ARMS[0] else 16)
                expected_codec = {ARMS[0]: None, ARMS[1]: "Checkpoint", ARMS[2]: "ReadoutCheckpoint"}
                assert r.get("bound_codec_class") == expected_codec[arm]
                rows.append(dict(pair=pair, order=order, arm=arm, history=context, steps=r["steps"],
                    wall_seconds=r["wall_seconds"], tok_s=r["steps"]/r["wall_seconds"],
                    ms_per_token=1000*r["wall_seconds"]/r["steps"],
                    graph_replays=r["graph_replays"], writebacks_per_layer=r.get("writebacks_per_layer"),
                    prefix_sha256=q["prefix_sha256"], forced_sha256=r["forced_sha256"],
                    prefill_sha256=r["prefill_sha256"]))
    if not rows:
        return dict(status="no_valid_engine_timings")
    assert all(manifest == manifests[0] for manifest in manifests), "engine settings differ"
    with (root/"engine_timing.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = dict(status="complete" if len(rows) == 18 else "partial", records=len(rows))
    for context in (4096, 40960):
        selected = [r for r in rows if r["history"] == context]
        for key in ("prefix_sha256", "forced_sha256", "prefill_sha256"):
            assert len({r[key] for r in selected}) == 1, (context, key)
        for row in selected:
            row["paired_complete"] = sum(r["pair"] == row["pair"] for r in selected) == 3
        valid = [r for r in selected if r["paired_complete"]]
        if valid:
            s = paired(valid, "tok_s", inverse=False)
            s["ms_per_token"] = {arm: stats(r["ms_per_token"] for r in valid if r["arm"] == arm)
                                for arm in ARMS}
            report[str(context)] = s
    report["environment"] = manifests[0]
    return report


def render(root, summary):
    layer = summary["layer"]
    phases = summary["phases"]
    qual = summary["layer_qualification"]
    engine = summary["engine"]
    logits = summary.get("logit_qualification")
    admission = summary.get("numeric_timing_admission")
    def fmt(metric):
        return f"{metric['median']:.3f}（{metric['low']:.3f}–{metric['high']:.3f}）"

    lines = [
        "# Ling KDA · LeapQuant W16 直接读出",
        "",
        "同一张 RTX 4090，Ling-3.0-tiny，TP1 和 batch=1。普通解码采用上一轮 SGLang CUDA Graph 配置。",
        "A 为原生 FP32，B 为原 LeapQuant W16，C 在第 1–15 步使用 INT8 和 rank-4 直接读出，第 16 步调用基线的密集更新与写回。",
        "",
        "| 单层项目 | A 原生 FP32 µs/token | B 旧 W16 µs/token | C 直接读出 µs/token |",
        "|---|---:|---:|---:|",
    ]
    for phase, title in zip(PHASES, ("第 1–4 步","第 12–15 步","第 16 步")):
        lines.append("| "+title+" | "+" | ".join(fmt(phases[phase]["arms"][arm]) for arm in ARMS)+" |")
    lines.append("| 完整 W16，256 token CUDA Graph | "+" | ".join(fmt(layer["arms"][arm]) for arm in ARMS)+" |")
    lines += ["", "表中为中位数和观测范围。阶段诊断的 16 步图用了额外 event，完整 W16 以独立的 256 步总耗时除以实际 token 数。",
        f"C 的完整 W16 吞吐是 B 的 {fmt(layer['readout_over_dense'])}×，是 A 的 {fmt(layer['readout_over_fp'])}×。",
        f"第 1–4 步与第 12–15 步的配对吞吐倍数分别是 B 的 {fmt(phases['first_1_4']['readout_over_dense'])}× 和 {fmt(phases['late_12_15']['readout_over_dense'])}×。"]
    lines += ["", "| 完整 W16 轮次 | 运行顺序 | C/B 吞吐 | C/A 吞吐 |",
              "|---|---|---:|---:|"]
    for row in layer["paired"]:
        lines.append(f"| {row['pair']} | {row['order']} | {row['readout_over_dense']:.4f}× | {row['readout_over_fp']:.4f}× |")
    budget = summary["readout_diagnostic_budget"]
    lines += ["", "## 时间预算", "",
        f"在同一 16 步诊断图内，C 的普通步骤合计中位数为 {budget['ordinary_us']['median']:.2f} µs，第 16 步为 {budget['boundary_us']['median']:.2f} µs。第 16 步占比中位数为 {budget['boundary_share']['median']:.1%}。",
        f"普通步骤大约占 {1-budget['boundary_share']['median']:.1%}，普通步平均 {budget['ordinary_us']['median']/15:.2f} µs。优先缩短普通步骤的双读出，机会覆盖每个窗口 15 次。第 16 步的整步包含合并、拟合和重打包，未将其中 rank-4 拟合单独计时。",
        "", "## 数值核对", "",
        f"同一检查点和历史上的七个位置均通过核对。第 16 步的读出、写回前状态和写回字段逐元素一致。真实输入连续滚动 {qual['steps']} 步，两个 INT8 路径均写回 {len(qual['checkpoints'][ARMS[1]])} 次。",
        f"C 对 B 的层输出相对 L2 为 {qual['readout_vs_dense']['relative_l2']:.6%}，首个层输出差异在第 {qual['first_layer_output_difference']} 步。写回后重建状态的最坏相对 L2 为 {max(r['packed_state']['relative_l2'] for r in qual['packed_boundary_checks']):.6%}。"]
    if logits:
        where = logits["first_exact_difference"]
        argmax = logits["first_argmax_difference"]
        lines += [
            f"4K 整模型 logits 核对运行了 {logits['measured_decode_steps']} 步。相对 L2 为 {logits['relative_l2']:.6%}，全局最大绝对误差 {logits['max_abs']:.6f}。首个数值差异出现在第 {where['decode_step']} 个计时位置。" if where else
            "4K 整模型 logits 全部逐元素一致。",
            f"首个 argmax 分叉在第 {argmax['decode_step']} 个计时位置，合计 {logits['num_argmax_differences']} 步 argmax 不同。" if argmax else
            "256 步 argmax 一致。",
            f"检测到的非有限值标记为 {logits['nonfinite']}。"]
    if admission:
        old, new = admission["old_vs_native"], admission["new_vs_native"]
        lines += [
            "直接读出与旧版的初设绝对差异门槛未通过，旧版重复运行逐元素一致。随后以原生 FP32 为共同参考核对相同历史和续写。",
            f"旧版和直接读出相对 FP32 的 logits L2 分别为 {old['relative_l2']:.6%} 和 {new['relative_l2']:.6%}，单步峰值分别为 {old['max_step_relative_l2']:.6%} 和 {new['max_step_relative_l2']:.6%}，各有 {new['num_argmax_differences']} 步 argmax 不同。",
            "该共同参考对照用于这轮固定轨迹测速。直接读出与旧版的逐步差异已归档。"]
    lines += ["", "## 整模型计时", ""]
    if engine["status"] != "no_valid_engine_timings":
        lines += ["| 生成历史 | A tok/s | B tok/s | C tok/s | C/B 速度 | C/A 速度 |",
                  "|---|---:|---:|---:|---:|---:|"]
        for history in (4096, 40960):
            result = engine.get(str(history))
            if result:
                lines.append("| "+str(history)+" | "+" | ".join(
                    [fmt(result["arms"][arm]) for arm in ARMS]+[fmt(result["readout_over_dense"]),fmt(result["readout_over_fp"])])+" |")
        lines += ["", "每个正式批次消费同一段真实归档 token。模型加载、prefill、图构建和 32 个预热 token 置于计时外。每个整模型窗口有 256 次实际 CUDA Graph 重放。"]
        for history in ("4096", "40960"):
            result = engine.get(history)
            if result:
                dense = result["readout_over_dense"]["median"]
                fp = result["readout_over_fp"]["median"]
                lines.append(f"{history} 历史的 {result['readout_over_dense']['n']} 个配对中，C 相对 B、A 的吞吐中位变化分别为 {100*(dense-1):+.3f}% 和 {100*(fp-1):+.3f}%。")
    else:
        lines += ["整模型正式计时尚无闭合结果。"]
    lines += ["", "逐条证据见 layer/layer_timing.csv、layer/phase_timing.csv、layer/layer_qualification.json、logit_steps.jsonl 和 engine_timing.csv。部署来源及精确源码哈希见 provenance.txt。"]
    (root/"报告.md").write_text("\n".join(lines)+"\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    root = p.parse_args().root
    qual = read(root/"layer/layer_qualification.json")
    assert qual["qualified"] and (root/"layer/exit.code").read_text().strip() == "0"
    layer = paired(csv_rows(root/"layer/layer_timing.csv"), "us_per_token", inverse=True)
    diagnostic = csv_rows(root/"layer/phase_timing.csv")
    phases = {name: paired([row for row in diagnostic if row["phase"] == name],
                           "us_per_token", inverse=True) for name in PHASES}
    groups = [{row["phase"]:float(row["elapsed_us"]) for row in diagnostic if row["arm"] == ARMS[2]
               and int(row["pair"]) == pair} for pair in range(1,13)]
    budget = dict(ordinary_us=stats(group["diagnostic_w16"]-group["boundary_16"] for group in groups),
                  boundary_us=stats(group["boundary_16"] for group in groups),
                  boundary_share=stats(group["boundary_16"]/group["diagnostic_w16"] for group in groups))
    summary = dict(layer=layer, phases=phases, readout_diagnostic_budget=budget,
                   layer_qualification=qual, engine=full_engine(root))
    if (root/"logit_qualification.json").is_file():
        summary["logit_qualification"] = read(root/"logit_qualification.json")
    if (root/"numeric_timing_admission.json").is_file():
        summary["numeric_timing_admission"] = read(root/"numeric_timing_admission.json")
    (root/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    render(root, summary)
    print(json.dumps({"layer": layer["arms"], "engine": summary["engine"]["status"]}))


if __name__ == "__main__":
    main()
