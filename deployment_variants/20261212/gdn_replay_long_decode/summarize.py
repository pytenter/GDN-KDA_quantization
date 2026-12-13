"""Recompute full-batch decode windows from scheduler commits and CUDA events."""

from argparse import ArgumentParser
from collections import Counter
import csv
import json
from pathlib import Path


STAGES = ("draft", "verify_forward", "accept", "state_commit", "verify_other")


def load(folder, name):
    return json.loads((folder / name).read_text())


def load_rounds(folder):
    return [json.loads(line) for line in (folder / "rounds.jsonl").read_text().splitlines()]


def request_signature(rows):
    return [(r["case_id"], r["output_sha256"], r["output_tokens"], r["verify_rounds"]) for r in rows]


def first_difference(left, right):
    for i, (a, b) in enumerate(zip(left, right), 1):
        if a != b:
            return i
    return min(len(left), len(right)) + 1 if len(left) != len(right) else None


def windows(rounds, ids):
    clean = []
    for before, row in zip(rounds, rounds[1:]):
        if row["mode"] != "DECODE" or before["mode"] != "DECODE" or set(row["ids"]) != ids:
            continue
        advances = [row["after"][rid] - row["before"][rid] for rid in row["ids"]]
        if min(advances) <= 0:
            continue
        assert row["verify_graph"] and row["verify_positions_per_request"] == 4
        assert row["done_ns"] > before["done_ns"]
        clean.append({**row, "wall_ms": (row["done_ns"] - before["done_ns"]) / 1e6,
                      "tokens": sum(advances)})
    early = [row for row in clean if max(row["after"].values()) <= 1024]
    late = [row for row in clean if min(row["before"].values()) >= 7168]
    return {"early": early, "late": late}, clean


def stage_times(row):
    spans = row["gpu_intervals_ms"]
    wanted = {"draft", "verify_forward", "accept", "state_commit", "verify_total", "draft_extend"}
    if set(spans) != wanted:
        raise RuntimeError(f"Missing or unexpected stage events in round {row['forward_iter']}: {spans}")
    serial = [spans[name] for name in ("draft", "verify_forward", "accept", "state_commit", "draft_extend")]
    if any(left[1] > right[0] for left, right in zip(serial, serial[1:])):
        raise RuntimeError("Profile has overlapping main-stream intervals")
    assert spans["verify_total"][0] <= serial[1][0] <= serial[3][1] <= spans["verify_total"][1]
    measured = row["gpu_elapsed_ms"]
    assert set(measured) == wanted
    verify_other = measured["verify_total"] - sum(measured[name] for name in ("verify_forward", "accept", "state_commit"))
    return {"draft": measured["draft"] + measured["draft_extend"],
            "verify_forward": measured["verify_forward"], "accept": measured["accept"],
            "state_commit": measured["state_commit"], "verify_other": verify_other,
            "draft_propose": measured["draft"], "draft_extend": measured["draft_extend"]}


def metrics(rows, batch, profile):
    if not rows:
        return None
    starts = {rid: rows[0]["before"][rid] for rid in rows[0]["ids"]}
    ends = {rid: rows[-1]["after"][rid] for rid in rows[-1]["ids"]}
    n = len(rows)
    total = sum(r["tokens"] for r in rows)
    wall = sum(r["wall_ms"] for r in rows)
    result = dict(rounds=n, tokens=total, observed_batch=batch, starts=starts, ends=ends,
                  wall_ms=wall / n, tok_per_request_round=total / (batch * n),
                  tokens_per_round_by_request={rid: sum(r["after"][rid] - r["before"][rid] for r in rows) / n
                                               for rid in starts},
                  wall_ms_per_token=wall / total, tokens_per_second=total / (wall / 1000))
    if profile:
        stages = [stage_times(row) for row in rows]
        names = tuple(stages[0])
        sums = {name: sum(stage[name] for stage in stages) for name in names}
        result.update(gpu_ms_per_round={key: val / n for key, val in sums.items()},
                      gpu_ms_per_token={key: val / total for key, val in sums.items()})
    return result


def summarize_pair(root, band, batch):
    baseline = root / "results" / f"{band}k-b{batch}-throughput"
    profile = root / "results" / f"{band}k-b{batch}-profile"
    for folder in (baseline, profile):
        assert load(folder, "complete.json")["passed"], folder
    base_manifest = load(baseline, "manifest.json")
    prof_manifest = load(profile, "manifest.json")
    for key in ("inputs", "gpu_uuid", "argv", "model_files", "config", "source_sha256"):
        assert base_manifest[key] == prof_manifest[key], key
    base_rows = load(baseline, "requests.json")
    prof_rows = load(profile, "requests.json")
    paired = request_signature(base_rows) == request_signature(prof_rows)
    divergences = []
    assert len(base_rows) == len(prof_rows) == batch
    for normal, diag in zip(base_rows, prof_rows):
        if normal["output_sha256"] != diag["output_sha256"]:
            position = first_difference(normal["output_ids"], diag["output_ids"])
            divergences.append({"case_id": normal["case_id"], "first_token_mismatch_1based": position})
    base_windows, base_full = windows(load_rounds(baseline), set(base_manifest["rids"]))
    prof_windows, prof_full = windows(load_rounds(profile), set(prof_manifest["rids"]))
    results = {key: dict(throughput=metrics(base_windows[key], batch, False),
                         profile=metrics(prof_windows[key], batch, True)) for key in ("early", "late")}
    bands = [r["prompt_tokens"] for r in base_rows]
    replay_shapes = Counter()
    for row in base_full:
        shape = tuple((stage, val["real_requests"], val["graph_requests"], val["input_rows"])
                      for stage, val in sorted(row["graph"].items()))
        replay_shapes[shape] += 1
    return dict(input_band=band, batch=batch, input_min=min(bands), input_max=max(bands),
                output_hashes_and_verify_counts_match=paired,
                divergences=divergences, graph_shapes=[{"shape": shape, "rounds": n}
                                                       for shape, n in replay_shapes.items()],
                full_rounds=dict(throughput=len(base_full), profile=len(prof_full)), windows=results,
                full_end_positions=dict(throughput=base_full[-1]["after"] if base_full else None,
                                        profile=prof_full[-1]["after"] if prof_full else None),
                paths=dict(throughput=str(baseline), profile=str(profile)))


def compare_batch_one(root, main_runs, controls):
    values = []
    for main, control in zip(main_runs, controls):
        band = main["input_band"]
        single_path = root / "results" / f"{band}k-b1-throughput"
        common_path = root / "results" / f"{band}k-b{main['batch']}-throughput"
        single = load(single_path, "requests.json")[0]
        common = load(common_path, "requests.json")[0]
        assert single["case_id"] == common["case_id"]
        sections = {}
        for segment in ("early", "late"):
            left = control["windows"][segment]["throughput"]
            right = main["windows"][segment]["throughput"]
            if left and right:
                sections[segment] = {
                    "throughput_ratio": right["tokens_per_second"] / left["tokens_per_second"],
                    "wall_per_round_ratio": right["wall_ms"] / left["wall_ms"],
                    "tokens_per_request_round_ratio": right["tok_per_request_round"] / left["tok_per_request_round"],
                    "common_prompt_tokens_per_round_ratio": (
                        right["tokens_per_round_by_request"][common["rid"]]
                        / left["tokens_per_round_by_request"][single["rid"]]),
                }
        values.append(dict(input_band=band, case_id=single["case_id"], windows=sections,
                           first_token_mismatch_1based=first_difference(single["output_ids"], common["output_ids"])))
    return values


def render_capacity(capacity):
    names = {"profiled_kv_pool_smaller_than_batched_prompts": "引擎核准的 KV 池小于输入总长",
             "scheduler_split_before_requests_finished": "请求提前拆批",
             "engine_running_request_limit": "活跃请求槽不足", "kv_pool_retraction": "KV 池触发抢占"}
    table = ["| 输入档 | 实际候选 batch | 核准 KV 位置 | 输入总 token | 满批验证轮 | 结果 |",
             "|---|---:|---:|---:|---:|---|"]
    for group in ("chosen", "next_batch"):
        for row in sorted(capacity[group].values(), key=lambda x: x["band"]):
            reason = "通过" if row["passed"] else names.get(row["limit"], row["limit"])
            table.append(f"| {row['band']}K | {row['batch']} | {row['available_kv_tokens']} | "
                         f"{row['total_prompt_tokens']} | {row['full_decode_rounds'] or 0} | {reason} |")
    return "\n".join(table)


def render_batch_comparison(comparisons):
    table = ["| 输入档 | 输出段 | 整卡吞吐倍数 | 整轮耗时变化 | 每请求提交量变化 | 首个同题输出分叉 |",
             "|---|---|---:|---:|---:|---:|"]
    for run in comparisons:
        for segment, row in run["windows"].items():
            label = "前段" if segment == "early" else "后段"
            wall = (row["wall_per_round_ratio"] - 1) * 100
            tokens = (row["tokens_per_request_round_ratio"] - 1) * 100
            diff = run["first_token_mismatch_1based"] or "输出一致"
            table.append(f"| {run['input_band']}K | {label} | {row['throughput_ratio']:.3f}× | "
                         f"{wall:+.3f}% | {tokens:+.3f}% | {diff} |")
    return "\n".join(table)


def render_table(rows):
    headings = ["输入档", "实际输入", "实际 batch", "输出段", "满轮数（吞吐 / 分项）", "草稿 GPU ms/轮",
                "验证 forward GPU ms/轮", "接受 GPU ms/轮", "递归提交 GPU ms/轮", "验证其余 GPU ms/轮",
                "整轮 wall ms", "提交 token/请求/轮", "整卡 decode tok/s"]
    table = ["| " + " | ".join(headings) + " |", "|" + "---|" * len(headings)]
    for run in rows:
        for segment, record in run["windows"].items():
            normal, diag = record["throughput"], record["profile"]
            stage = (diag or {}).get("gpu_ms_per_round", {})
            values = [f"{run['input_band']}K", f"{run['input_min']}–{run['input_max']}", str(run["batch"]),
                      "前 1,024" if segment == "early" else "最后 1,024",
                      f"{(normal or {}).get('rounds', 0)} / {(diag or {}).get('rounds', 0)}"]
            values.extend(f"{stage[key]:.3f}" if key in stage else "—" for key in STAGES)
            values.extend(f"{normal[key]:.3f}" if normal else "—"
                          for key in ("wall_ms", "tok_per_request_round", "tokens_per_second"))
            table.append("| " + " | ".join(values) + " |")
    return "\n".join(table)


def render_normalized(rows):
    table = ["| 输入档 | 实际 batch | 输出段 | 草稿 | 验证 forward | 接受 | 递归提交 | 验证其余 | 整轮 wall |",
             "|---|---|---|---|---|---|---|---|---|"]
    for run in rows:
        for segment, record in run["windows"].items():
            normal, diag = record["throughput"], record["profile"]
            stages = (diag or {}).get("gpu_ms_per_token", {})
            values = [f"{run['input_band']}K", str(run["batch"]), "前段" if segment == "early" else "后段"]
            values.extend(f"{stages[key]:.3f}" if key in stages else "—" for key in STAGES)
            values.append(f"{normal['wall_ms_per_token']:.3f}" if normal else "—")
            table.append("| " + " | ".join(values) + " |")
    return "\n".join(table)


def render_growth(runs):
    table = ["| 输入档 | 草稿 GPU ms/轮 | 验证 forward GPU ms/轮 | 接受 GPU ms/轮 | 状态提交 GPU ms/轮 | 整轮 wall ms |",
             "|---|---:|---:|---:|---:|---:|"]
    for run in runs:
        first, last = (run["windows"][segment] for segment in ("early", "late"))
        if not all(first.values()) or not all(last.values()):
            continue
        gpu = [last["profile"]["gpu_ms_per_round"][key] - first["profile"]["gpu_ms_per_round"][key]
               for key in STAGES[:4]]
        wall = last["throughput"]["wall_ms"] - first["throughput"]["wall_ms"]
        deltas = ("0.000" if abs(val) < 0.0005 else f"{val:+.3f}" for val in (*gpu, wall))
        table.append(f"| {run['input_band']}K | " + " | ".join(deltas) + " |")
    return "\n".join(table)


def csv_rows(runs):
    for run in runs:
        for segment, data in run["windows"].items():
            row = {"input_band_k": run["input_band"], "batch": run["batch"], "segment": segment,
                   "input_min": run["input_min"], "input_max": run["input_max"],
                   "output_match": run["output_hashes_and_verify_counts_match"]}
            for mode in ("throughput", "profile"):
                result = data[mode] or {}
                for key in ("rounds", "tokens", "wall_ms", "tok_per_request_round", "tokens_per_second", "wall_ms_per_token"):
                    row[f"{mode}_{key}"] = result.get(key)
            for stage in (*STAGES, "draft_propose", "draft_extend"):
                for unit in ("round", "token"):
                    row[f"{stage}_gpu_ms_per_{unit}"] = (data["profile"] or {}).get(f"gpu_ms_per_{unit}", {}).get(stage)
            yield row


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    root = args.root
    capacity = load(root, "common-batch.json")
    batch = capacity["batch"]
    main_rows = [summarize_pair(root, band, batch) for band in (8, 32)]
    controls = [summarize_pair(root, band, 1) for band in (8, 32)] if batch > 1 else []
    comparisons = compare_batch_one(root, main_rows, controls)
    results = dict(capacity=capacity, common_batch=main_rows, batch_one=controls, cross_batch=comparisons)
    (root / "summary.json").write_text(json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    rows = list(csv_rows(main_rows + controls))
    with (root / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({k: f"{v:.3f}" if isinstance(v, float) else v for k, v in row.items()} for row in rows)
    device = load(Path(main_rows[0]["paths"]["throughput"]), "manifest.json")
    graph_shapes = [shape for row in main_rows for shape in row["graph_shapes"]]
    verify_shapes = {entry[1:] for row in graph_shapes for entry in row["shape"] if entry[0] == "verify"}
    markdown = ["# GDN 完整草稿长解码瓶颈", "",
                f"实卡为 {device['gpu']}，SGLang {device['sglang']}，FP32 B-Replay。"
                f"当前配置下最大共同实际 batch 为 **{batch}**。", "",
                "## 容量探测", "", render_capacity(capacity), "",
                "## 最大共同 batch", "", render_table(main_rows), ""]
    if verify_shapes == {(batch, batch, batch * 4)}:
        markdown.extend([f"满批每轮核对到 {batch} 条真实请求，目标验证共 {batch * 4} 个 query 位置。"
                         "CUDA Graph 的捕获档与实际请求数一致，padding 为 0。", ""])
    markdown.extend(["## 最大共同 batch 的后段减前段", "", render_growth(main_rows), ""])
    if controls:
        markdown.extend(["## Batch 1 对照", "", render_table(controls), ""])
        markdown.extend([f"## Batch {batch} 相对 batch 1", "", render_batch_comparison(comparisons), "",
                         "Batch 1 复用共同批次的第一个提示。若同题随批次出现输出分叉，提交量差异包含生成轨迹的影响。", ""])
    markdown.extend(["## 每个实际提交 token 的耗时（ms）", "", render_normalized(main_rows + controls), ""])
    markdown.extend([
        "整轮墙钟来自正式运行连续 decode 结果提交之间的时间。首个 decode 轮与 prefill 可能重叠，已排除。",
        "两个长度段只统计整批每条请求都在该段内提交 token 的轮次。后段没有满轮时，该项记为缺失。",
        "GPU 分项来自独立复跑。草稿包括提议和草稿续写，递归提交包括接受位置的写回与 Replay 游标推进。",
        "验证前向含模型实际执行的递归计算及其 checkpoint 合并。其余验证耗时包括准备、后续输出处理与等待。",
        "GPU 分项按主计算流的事件区间计算。启用时间重叠时不把 GPU 区间相加当作请求墙钟。", "",
    ])
    (root / "summary.md").write_text("\n".join(markdown))


if __name__ == "__main__":
    main()
