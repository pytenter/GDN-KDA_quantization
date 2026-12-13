"""Join actual scheduler rounds to GPU Graph nodes and old-style stream windows."""

from argparse import ArgumentParser
from bisect import bisect_right
from collections import Counter, defaultdict
import json
from pathlib import Path
import sqlite3
from statistics import mean


def jsonl(path):
    with path.open() as stream:
        return [json.loads(row) for row in stream]


def emit(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def duration_union(intervals):
    total = 0
    right = 0
    for start, end in sorted(intervals):
        total += max(0, end - max(start, right))
        right = max(end, right)
    return total


def target_nodes(path):
    with sqlite3.connect(path) as db:
        ranges = defaultdict(list)
        for text, start, end, tid in db.execute(
            "SELECT text,start,end,globalTid FROM NVTX_EVENTS WHERE text LIKE 'GDN_STUDY_VERIFY_%' AND end IS NOT NULL"
        ):
            ranges[tid].append((start, end, int(text.rsplit("_", 1)[1])))
        launch_map = defaultdict(set)
        for tid, spans in ranges.items():
            spans.sort()
            starts = [row[0] for row in spans]
            launched = db.execute(
                "SELECT r.start,r.correlationId FROM CUPTI_ACTIVITY_KIND_RUNTIME r "
                "JOIN StringIds s ON s.id=r.nameId WHERE r.globalTid=? AND s.value LIKE 'cudaGraphLaunch%'",
                (tid,),
            )
            for time, correlation in launched:
                i = bisect_right(starts, time) - 1
                if i >= 0 and time <= spans[i][1]:
                    launch_map[correlation].add(spans[i][2])
        assert launch_map and all(len(rounds) == 1 for rounds in launch_map.values()), path
        nodes = defaultdict(list)
        for correlation, graph_node, name, start, end, stream, gx, gy, gz in db.execute(
            "SELECT k.correlationId,k.graphNodeId,s.value,k.start,k.end,k.streamId,k.gridX,k.gridY,k.gridZ "
            "FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName WHERE k.graphNodeId>0"
        ):
            if correlation in launch_map:
                iteration = next(iter(launch_map[correlation]))
                nodes[iteration].append(dict(name=name, start=start, end=end, stream=stream,
                                             grid=[gx, gy, gz], node=graph_node, correlation=correlation))
        assert nodes, path
        return nodes


def category(name):
    if "gdn_replayssm_exact_fold_kernel" in name:
        return "checkpoint_fold"
    if "gdn_replayssm_spec_circular_kernel" in name:
        return "gdn_verify"
    if name in {"_fwd_kernel", "_fwd_kernel_unified", "_verify_prefix_stage1", "_verify_combine_stage2",
                "_verify_mla_prefix_stage1", "_verify_mla_combine_stage2"}:
        return "full_attention"
    return "other_forward_kernels"


def stage_inventory(rounds):
    counts = Counter(node["name"] for nodes in rounds.values() for node in nodes)
    return [{"name": name, "launches": count, "category": category(name)}
            for name, count in counts.most_common()]


def group_round(record, meta, nodes):
    assert meta["graph"] and meta["graph_requests"] == meta["real_requests"] == 2 and meta["query_rows"] == 8
    assert meta["ids"] == record["ids"]
    sizes = [x["history_kv"] for x in meta["positions"]]
    assert sizes == [x["seq_lens"] for x in meta["positions"]], meta
    buckets = defaultdict(list)
    for node in nodes:
        buckets[category(node["name"])].append((node["start"], node["end"]))
    assert len(buckets["checkpoint_fold"]) == 24 and len(buckets["gdn_verify"]) == 48
    assert len(buckets["full_attention"]) in (8, 16), Counter(n["name"] for n in nodes)
    assert len(nodes) == len({(node["correlation"], node["node"]) for node in nodes}), "Found duplicate Graph nodes"
    intervals = [(node["start"], node["end"]) for node in nodes]
    kernel_union_ms = duration_union(intervals) / 1e6
    sums = {key: duration_union(spans) / 1e6 for key, spans in buckets.items()}
    gpu = record["gpu_elapsed_ms"]
    sums.update(verify_forward=gpu["verify_forward"], graph_and_boundary=gpu["verify_forward"] - kernel_union_ms,
                cross_category_overlap=sum(sums.values()) - kernel_union_ms,
                accept=gpu["accept"], commit=gpu["state_commit"])
    return dict(iteration=record["forward_iter"], history_kv=sizes, positions=meta["positions"],
                flush_requests=sum(x["flush_flag"] != 0 and x["write_pos"] > 0 for x in meta["positions"]),
                gpu_ms=sums, graph_nodes=len(nodes), streams=sorted({node["stream"] for node in nodes}))


def profile_summary(rows):
    result = dict(rounds=len(rows),
                  history_kv_ranges=[list(span) for span in zip(
                      map(min, zip(*(row["history_kv"] for row in rows))),
                      map(max, zip(*(row["history_kv"] for row in rows))))],
                  gpu_ms={key: mean(r["gpu_ms"][key] for r in rows) for key in rows[0]["gpu_ms"]},
                  flush_request_rate=sum(r["flush_requests"] for r in rows) / (2 * len(rows)),
                  flush_round_rate=sum(r["flush_requests"] > 0 for r in rows) / len(rows))
    result["flush_groups"] = {}
    for count in (0, 1, 2):
        match = [row for row in rows if row["flush_requests"] == count]
        if match:
            result["flush_groups"][count] = {
                "rounds": len(match),
                "gpu_ms": {key: mean(r["gpu_ms"][key] for r in match) for key in (
                    "gdn_verify", "checkpoint_fold", "verify_forward", "full_attention")},
            }
    return result


def analyze_verify(root, baseline):
    folder = root / "results/verify"
    assert json.loads((folder / "complete.json").read_text())["passed"]
    manifests = [json.loads((path / "manifest.json").read_text()) for path in (baseline, folder)]
    for key in ("config", "batch", "gpu_uuid", "inputs", "input_manifest_sha", "source_sha256",
                "max_new_tokens", "model_files", "temperature", "top_k", "top_p", "seed",
                "sglang", "torch", "cuda", "triton"):
        assert manifests[0][key] == manifests[1][key], (key, manifests)
    def execution_args(manifest):
        args = list(manifest["argv"])
        for flag in ("--model-path", "--speculative-draft-model-path"):
            args[args.index(flag) + 1] = "verified-model"
        return args
    assert execution_args(manifests[0]) == execution_args(manifests[1])
    fingerprints = [[(row["output_sha256"], row["verify_rounds"], row["output_tokens"])
                     for row in json.loads((path / "requests.json").read_text())] for path in (baseline, folder)]
    assert fingerprints[0] == fingerprints[1], fingerprints
    rounds = jsonl(folder / "rounds.jsonl")
    meta = {row["iteration"]: row for row in jsonl(folder / "study-rounds.jsonl")}
    nodes = {}
    for path in sorted((root / "results").glob("verify-nodes.*.sqlite")):
        hits = target_nodes(path)
        assert not (hits.keys() & nodes.keys()), path
        nodes.update(hits)
    emit(root / "verify-kernel-inventory.json", stage_inventory(nodes))
    assert nodes
    selected = dict(early=[], late=[])
    for previous, row in zip(rounds, rounds[1:]):
        if previous["mode"] != "DECODE" or row["mode"] != "DECODE" or len(row["ids"]) != 2:
            continue
        if any(row["after"][rid] <= row["before"][rid] for rid in row["ids"]):
            continue
        early = max(row["after"].values()) <= 1024
        late = min(row["before"].values()) >= 7168
        if early or late:
            index = row["forward_iter"]
            assert index in nodes and index in meta, ("missing profiled verify", index, early, late)
            label = "early" if early else "late"
            assert meta[index]["segment"] == label
            selected[label].append(group_round(row, meta[index], nodes[index]))
    with (root / "verify-breakdown-rounds.jsonl").open("w") as stream:
        for name, rows in selected.items():
            for row in rows:
                stream.write(json.dumps({"segment": name, **row}, separators=(",", ":")) + "\n")
    summary = {label: profile_summary(rows) for label, rows in selected.items()}
    summary["delta_gpu_ms"] = {key: value - summary["early"]["gpu_ms"][key]
                               for key, value in summary["late"]["gpu_ms"].items()}
    early, late = summary["early"], summary["late"]
    groups_before, groups_after = early["flush_groups"], late["flush_groups"]
    if groups_before.keys() == groups_after.keys():
        change = {}
        for name in ("checkpoint_fold", "gdn_verify", "verify_forward"):
            weights_before = {key: value["rounds"] / early["rounds"] for key, value in groups_before.items()}
            weights_after = {key: value["rounds"] / late["rounds"] for key, value in groups_after.items()}
            cost_before = {key: value["gpu_ms"][name] for key, value in groups_before.items()}
            cost_after = {key: value["gpu_ms"][name] for key, value in groups_after.items()}
            change[name] = dict(
                within_flush_groups_ms=sum(weights_before[k] * (cost_after[k] - cost_before[k]) for k in weights_before),
                flush_group_mix_ms=sum((weights_after[k] - weights_before[k]) * cost_after[k] for k in weights_after),
            )
        summary["descriptive_flush_mix"] = change
    summary["same_output_and_verify_rounds"] = True
    emit(root / "verify-breakdown.json", summary)


def analyze_positions(root):
    folder = root / "results/positions"
    complete = json.loads((folder / "complete.json").read_text())
    assert complete["passed"] and complete["output_tokens"] == 81920
    stream = json.loads((folder / "stream.json").read_text())
    rounds = jsonl(folder / "rounds.jsonl")
    measure = {row["iteration"]: row for row in jsonl(folder / "study-rounds.jsonl")}
    data = []
    for horizon, window in stream["windows"].items():
        horizon = int(horizon)
        start = window["start"]["tokens"]
        end = window["end"]["tokens"]
        stream_commits = []
        profile = []
        for previous, row in zip(rounds, rounds[1:]):
            if row["mode"] != "DECODE":
                continue
            rid, = row["ids"]
            before, after = row["before"][rid], row["after"][rid]
            if start <= before < after <= end:
                stream_commits.append(after - before)
            # Stream packets can skip the nominal horizon by more than one
            # packet. Use the same nominal 2,048-token interval at every point
            # for the GPU timers, and keep the original packet denominator.
            if horizon - 2048 <= before < after <= horizon:
                assert previous["mode"] == "DECODE" and row["done_ns"] > previous["done_ns"]
                metrics = measure[row["forward_iter"]]
                assert metrics["graph"] and metrics["real_requests"] == metrics["graph_requests"] == 1
                assert metrics["query_rows"] == row["verify_positions_per_request"] == 4
                assert metrics["positions"][0]["history_kv"] == metrics["positions"][0]["seq_lens"]
                profile.append((before, after, (row["done_ns"] - previous["done_ns"]) / 1e9, metrics))
        assert sum(stream_commits) == window["tokens"], (horizon, window, len(stream_commits))
        assert profile
        kv = [m["positions"][0]["history_kv"] for _, _, _, m in profile]
        n = len(stream_commits)
        wall = window["seconds"]
        committed = window["tokens"]
        nominal_committed = sum(b-a for a,b,_,_ in profile)
        nominal_wall = sum(s for _,_,s,_ in profile)
        data.append(dict(horizon=horizon, actual_start=start, actual_end=end, prompt_tokens=stream["prompt_tokens"],
                         total_context_end=end + stream["prompt_tokens"], history_kv=[min(kv), max(kv)],
                         includes_post_eos=window["includes_post_eos"], first_eos=stream["first_eos"],
                         left_window_expanded=window.get("left_window_expanded", False),
                         rounds=n, seconds=wall, tokens=committed, tok_s=committed / wall,
                         wall_ms_per_round=wall * 1000 / n, committed_per_round=committed / n,
                         profile_positions=[profile[0][0], profile[-1][1]], profile_rounds=len(profile),
                         scheduler_tokens=nominal_committed, scheduler_seconds=nominal_wall,
                         profile_scheduler_tok_s=nominal_committed / nominal_wall,
                         scheduler_committed_per_round=nominal_committed / len(profile),
                         scheduler_wall_ms_per_round=nominal_wall * 1000 / len(profile),
                         draft_gpu_ms=mean(m["gpu_ms"]["draft"] + m["gpu_ms"]["draft_extend"] for _,_,_,m in profile),
                         verify_gpu_ms=mean(m["gpu_ms"]["verify_forward"] for _,_,_,m in profile)))
    assert sorted(row["horizon"] for row in data) == [10240, 40960, 81920]
    emit(root / "positions-summary.json", data)
    render_positions(root, data)


def render_positions(root, rows):
    rows = sorted(rows, key=lambda row: row["horizon"])
    scheduler = any(row["left_window_expanded"] for row in rows)
    report = ["# FP32 B-Replay 的 10K／40K／80K 连续解码", "",
              "上海普通 RTX 4090，TP1，batch 1，SGLang 0.5.19。AIME26 第 30 题输入为 178 token。"
              "沿用这一版 B-Replay 的 greedy、seed 1、完整草稿历史，真实连续生成 81,920 个新 token。"
              "目标每轮实际验证 4 个位置，Graph padding 为 0。", ""]
    if scheduler:
        report.extend(["80K 的流式包缺少局部窗口起点。主表三档统一使用名义里程碑前 2,048 个输出 token 内的完整解码轮。"
                       "整轮墙钟取连续调度器提交时刻，耗时和提交量使用同一批实测轮次。", ""])
    else:
        report.extend(["主表吞吐、整轮墙钟与提交量沿用历史流式端点计时。GPU 阶段统计使用同一名义"
                       "里程碑前 2,048 个输出 token 内的完整轮。", ""])
    report.extend(["| 生成里程碑 | 实际输出窗口 | 窗口末总上下文 | 纯解码 tok/s | 草稿 GPU ms/轮 | 目标验证 GPU ms/轮 | 整轮 wall ms | 提交 token/轮 |",
                   "|---|---|---:|---:|---:|---:|---:|---:|"])
    values = []
    for row in rows:
        if scheduler:
            start, end = row["profile_positions"]
            tps = row["profile_scheduler_tok_s"]
            wall = row["scheduler_wall_ms_per_round"]
            commit = row["scheduler_committed_per_round"]
        else:
            start, end = row["actual_start"], row["actual_end"]
            tps = row["tok_s"]
            wall = row["wall_ms_per_round"]
            commit = row["committed_per_round"]
        values.append((tps, wall, commit))
        report.append(f"| {row['horizon']:,} | {start:,}–{end:,} | {end+row['prompt_tokens']:,} | "
                      f"{tps:.3f} | {row['draft_gpu_ms']:.3f} | {row['verify_gpu_ms']:.3f} | {wall:.3f} | {commit:.3f} |")
    _, (tps40, wall40, c40), (tps80, wall80, c80) = values
    report.extend(["", f"40K 到 80K，吞吐变化 {(tps80/tps40-1)*100:+.3f}%，"
                   f"整轮耗时变化 {(wall80/wall40-1)*100:+.3f}%，每轮提交量变化 {(c80/c40-1)*100:+.3f}%。", "",
                   "## 历史流式端点与范围", "",
                   "| 名义生成位置 | 实际流式端点 | 提交 token | 秒 | tok/s | 窗口 |",
                   "|---|---|---:|---:|---:|---|"])
    for row in rows:
        label = "扩展到上一个包" if row["left_window_expanded"] else "局部"
        report.append(f"| {row['horizon']:,} | {row['actual_start']:,}–{row['actual_end']:,} | {row['tokens']:,} | "
                      f"{row['seconds']:.3f} | {row['tok_s']:.3f} | {label} |")
    eos = rows[0]["first_eos"]
    report.extend(["", f"首个 EOS 的生成位置为 {eos:,}，测试按固定输出预算继续生成。" if eos is not None
                   else "整条 81,920-token 轨迹内未出现检查的 EOS token。", "",
                   "阶段耗时用局部 CUDA events，草稿合计 proposal 和 draft extend。"
                   "本轮使用贪心采样，历史 AIME 跑数使用 temperature 1.0、top-k 20、top-p 0.95、presence penalty 1.5。"
                   "提示 token IDs 与原始哈希匹配。", "",
                   "旧表的 batch、输出位置及窗口端点定义见仓库内的 `results/long_decode/README.md`、"
                   "`results/long_decode/windows.jsonl` 与 `deployment_variants/20261205/dual_4090_long_decode/benchmark.py`。", ""])
    (root / "positions-report.md").write_text("\n".join(report))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--positions", action="store_true")
    args = parser.parse_args()
    if args.baseline:
        analyze_verify(args.root, args.baseline)
    if args.positions:
        analyze_positions(args.root)


if __name__ == "__main__":
    main()
