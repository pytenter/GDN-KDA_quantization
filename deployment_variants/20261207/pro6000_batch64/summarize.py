#!/usr/bin/env python3
"""Recompute full-batch decode throughput from the indexed vLLM receipts."""

from __future__ import annotations

import argparse
import json
import math
from hashlib import sha256
from itertools import product
from pathlib import Path
from statistics import median


MODELS = {"gdn": "Qwen3.5-9B / GDN", "kda": "Ling-3.0-tiny / KDA"}
CONTEXTS = (4096, 8192)
BATCH = 64
STEPS = 64
REPEATS = (1, 2, 3)
GROUPS = ("FP32-A", "LQ-A", "FP32-B", "LQ-B", "FP32-F", "LQ-F")
CONTRASTS = (
    ("LQ-A", "FP32-A"), ("LQ-B", "FP32-B"), ("LQ-F", "FP32-F"),
    ("LQ-F", "LQ-B"), ("LQ-F", "FP32-A"),
    ("FP32-B", "FP32-A"), ("FP32-F", "FP32-B"),
    ("FP32-F", "FP32-A"), ("LQ-B", "LQ-A"), ("LQ-F", "LQ-A"),
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def key_of(row):
    model, context = row["model"], row["context"]
    precision, strategy, repeat = row["precision"], row["strategy"], row["repeat"]
    require(model in MODELS and context in CONTEXTS and row["batch"] == BATCH,
            "unexpected model, context or batch")
    require(precision in ("fp", "lq") and strategy in ("A", "B", "F") and repeat in REPEATS,
            "unexpected precision, strategy or repeat")
    group = f"{'FP32' if precision == 'fp' else 'LQ'}-{strategy}"
    return model, context, group, repeat


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def hex_digest(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def receipt(root, row):
    directory = root / row["receipt"]
    timing_path, manifest_path = directory / "timing.json", directory / "manifest.json"
    for key, path in (("timing_sha256", timing_path), ("manifest_sha256", manifest_path)):
        require(sha256(path.read_bytes()).hexdigest() == row[key], f"index hash mismatch for {path.name}")
    require(read_json(directory / "exit.json")["returncode"] == 0, "process did not exit successfully")
    raw, manifest = read_json(timing_path), read_json(manifest_path)
    require(key_of(manifest) == key_of(row), "manifest case does not match index")
    require(manifest.get("diagnostic") is not True, "diagnostic run has no formal timing credit")
    width = 1 if row["strategy"] == "A" else 4
    require(manifest["steps"] == STEPS and manifest["width"] == width,
            "unexpected timed rounds or verification width")
    require(raw["active_rows"] == [[BATCH, BATCH * width, STEPS]] and raw["preemptions"] == 0,
            "not an uninterrupted full batch")
    replays = raw["graph_replays_per_round"]
    graph_count = 4 if (row["model"], row["strategy"]) == ("gdn", "F") else 1
    require(replays == [graph_count] * STEPS
            and sum(replays) == raw["graph_replays"], "missing per-round CUDA Graph replay")
    counts = raw["per_round"]
    require(len(counts) == STEPS and all(BATCH <= n <= BATCH * width for n in counts),
            "out-of-range per-round committed count")
    require(raw["committed"] == sum(counts), "aggregate committed count mismatch")
    seconds = raw["seconds"]
    require(math.isfinite(seconds) and seconds > 0, "nonpositive or nonfinite time")
    throughput = raw["committed"] / seconds
    require(math.isclose(raw["tok_s"], throughput, rel_tol=1e-9), "stored throughput differs from recomputation")
    inputs, outputs = manifest["inputs"], raw["outputs"]
    require(len(inputs) == BATCH and set(inputs) == set(outputs), "input/output request IDs do not match")
    require(all(meta["tokens"] == row["context"] and hex_digest(meta["sha256"])
                for meta in inputs.values()), "incomplete fixed-input evidence")
    require(all(STEPS <= meta["count"] <= STEPS * width and hex_digest(meta["sha256"])
                for meta in outputs.values()) and sum(meta["count"] for meta in outputs.values()) == raw["committed"],
            "incomplete output evidence or output committed count mismatch")
    require(isinstance(manifest["uuid"], str) and manifest["uuid"], "missing physical device UUID")

    refreshes = None
    before, after = raw.get("selection_before"), raw.get("selection_after")
    if row["strategy"] == "F":
        require(before and after and before["budget"] == after["budget"] == 2048,
                "missing F 2,048 history receipt")
        refreshes = after["refreshes"] - before["refreshes"]
        require(refreshes > 0 and after["last_refresh"]["source"] == "target"
                and after["dense_decode_reads"] == before["dense_decode_reads"],
                "no target-guided refresh or unexpected dense draft reads in the measured window")

    config = manifest.get("config", {})
    input_fingerprint = sha256(json.dumps(list(inputs.items()), sort_keys=True).encode()).hexdigest()
    protocol = {"uuid": manifest["uuid"], "ordered_inputs_sha256": input_fingerprint, "steps": STEPS}
    protocol.update({k: manifest.get(k) for k in (
        "vllm", "tilelang", "torch", "cuda", "warm_min", "max_new_tokens", "author_commit", "prefill_policy",
    )})
    protocol.update({k: config.get(k) for k in ("model", "tensor_parallel_size", "dtype", "kv_cache_dtype")})
    return {
        "repeat": row["repeat"], "receipt": row["receipt"], "gpu": manifest.get("gpu"),
        "seconds": seconds, "committed": raw["committed"], "tok_s": throughput,
        "ms_per_round": 1000 * seconds / STEPS,
        "tokens_per_request_per_round": raw["committed"] / (BATCH * STEPS),
        "peak_allocated_bytes": raw.get("peak_allocated_bytes"),
        "peak_reserved_bytes": raw.get("peak_reserved_bytes"),
        "refreshes": refreshes, "graph_replays": raw["graph_replays"],
        "protocol": protocol,
    }


def distribution(values):
    return None if not values else {"median": median(values), "min": min(values), "max": max(values)}


def summarize(index):
    accepted, attempts, invalid = {}, {}, []
    conflicting = set()
    with index.open(encoding="utf-8") as source:
        for number, line in enumerate(source, start=1):
            try:
                if not line.strip():
                    continue
                row = json.loads(line)
                key = key_of(row)
                attempts.setdefault(key, []).append(row)
                if row["status"] != "accepted":
                    continue
                candidate = receipt(index.parent, row)
                if key in accepted and accepted[key] != candidate:
                    conflicting.add(key)
                    raise ValueError("conflicting second accepted receipt for the same formal round")
                accepted[key] = candidate
            except (OSError, KeyError, AttributeError, ArithmeticError, TypeError, ValueError) as exc:
                invalid.append({"line": number, "error": str(exc)})
    for key in conflicting:
        del accepted[key]

    cohorts = []
    for model, context in product(MODELS, CONTEXTS):
        by_group = {
            name: {repeat: accepted[model, context, name, repeat] for repeat in REPEATS
                   if (model, context, name, repeat) in accepted}
            for name in GROUPS
        }
        groups, pairs = {}, {}
        for name, rounds in by_group.items():
            unavailable = {}
            for repeat in REPEATS:
                if repeat in rounds:
                    continue
                entries = attempts.get((model, context, name, repeat), [])
                status = entries[-1].get("status", "missing") if entries else "missing"
                unavailable[repeat] = "invalid-receipt" if status == "accepted" else status
            groups[name] = {
                "n": len(rounds), "repeats": list(rounds.values()), "unavailable": unavailable,
                "tok_s": distribution([item["tok_s"] for item in rounds.values()]),
            }
        for numerator, denominator in CONTRASTS:
            ratios, incompatible = {}, []
            for repeat in REPEATS:
                left, right = by_group[numerator].get(repeat), by_group[denominator].get(repeat)
                if left is None or right is None:
                    continue
                if left["protocol"] != right["protocol"]:
                    incompatible.append(repeat)
                    continue
                ratios[repeat] = left["tok_s"] / right["tok_s"]
            pairs[f"{numerator} / {denominator}"] = {
                "n": len(ratios), "repeats": ratios, "incompatible": incompatible,
                "ratio": distribution(list(ratios.values())),
            }
        all_six = []
        for repeat in REPEATS:
            if all(repeat in by_group[name] for name in GROUPS):
                first = by_group[GROUPS[0]][repeat]["protocol"]
                if all(by_group[name][repeat]["protocol"] == first for name in GROUPS):
                    all_six.append(repeat)
        cohorts.append({
            "model": model, "context": context, "batch": BATCH,
            "accepted": sum(len(rounds) for rounds in by_group.values()),
            "expected": len(GROUPS) * len(REPEATS), "complete_paired_repeats": all_six,
            "groups": groups, "paired": pairs,
        })
    return {
        "accepted": len(accepted), "expected": len(cohorts) * len(GROUPS) * len(REPEATS),
        "invalid_index_or_receipts": invalid, "cohorts": cohorts,
        "nonaccepted_attempts": [entry for sequence in attempts.values() for entry in sequence
                                 if entry.get("status") != "accepted"],
    }


def fmt(value):
    return "—" if value is None else f"{value:.3f}"


def fmt_stats(values):
    return "—" if values is None else f"{values['median']:.3f} [{values['min']:.3f}, {values['max']:.3f}]"


def render(result):
    lines = [
        "# RTX PRO 6000 · GDN / KDA batch 64 纯解码",
        "",
        f"有效正式计时 **{result['accepted']}/{result['expected']}**。每个模型与输入长度组合预期六组、每组三轮。",
        "吞吐用实际提交 token 除以同步解码墙钟时间。每轮包含真实写回、投机验证和刷新开销。",
        "加速比先对同卡、同输入、同一重复轮次求比，再取中位数。方括号内为实测最小值和最大值。",
    ]
    for cohort in result["cohorts"]:
        name = MODELS[cohort["model"]]
        lines.extend((
            "", f"## {name} · {cohort['context']:,} 输入 token", "",
            f"有效计时 {cohort['accepted']}/{cohort['expected']}，六组都可配对的轮次 {len(cohort['complete_paired_repeats'])}/3。",
            "", "| 配置 | 有效轮次 | R1 tok/s | R2 tok/s | R3 tok/s | 中位数及范围 tok/s |",
            "|---|---:|---:|---:|---:|---:|",
        ))
        for name, group in cohort["groups"].items():
            throughput = {row["repeat"]: row["tok_s"] for row in group["repeats"]}
            rounds = " | ".join(fmt(throughput.get(n)) for n in REPEATS)
            lines.append(f"| {name} | {group['n']}/3 | {rounds} | {fmt_stats(group['tok_s'])} |")
        lines.extend(("", "| 逐轮配对 | 有效轮次 | R1 | R2 | R3 | 中位数及范围 |", "|---|---:|---:|---:|---:|---:|"))
        for name, pair in cohort["paired"].items():
            rounds = " | ".join(fmt(pair["repeats"].get(n)) for n in REPEATS)
            lines.append(f"| {name} | {pair['n']}/3 | {rounds} | {fmt_stats(pair['ratio'])} |")
        lines.extend((
            "", "| 配置 | 重复 | 秒 | ms/轮 | 提交数 | token/请求/轮 | 峰值分配 GiB | 峰值保留 GiB | 刷新数 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ))
        for name, group in cohort["groups"].items():
            for row in group["repeats"]:
                peaks = [None if row[k] is None else row[k] / 2**30
                         for k in ("peak_allocated_bytes", "peak_reserved_bytes")]
                refresh = "—" if row["refreshes"] is None else str(row["refreshes"])
                lines.append(f"| {name} | {row['repeat']} | {fmt(row['seconds'])} | {fmt(row['ms_per_round'])} | "
                             f"{row['committed']} | {fmt(row['tokens_per_request_per_round'])} | "
                             f"{fmt(peaks[0])} | {fmt(peaks[1])} | {refresh} |")
        statuses = [f"{name} R{repeat} ({status})" for name, group in cohort["groups"].items()
                    for repeat, status in group["unavailable"].items()]
        if statuses:
            lines.extend(("", f"缺项包括 {', '.join(statuses)}。"))
    if result["invalid_index_or_receipts"]:
        lines.extend(("", f"索引或收据校验发现 {len(result['invalid_index_or_receipts'])} 项问题，详情见 JSON。"))
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=Path, help="index.jsonl or its enclosing run directory")
    parser.add_argument("--out", type=Path, help="summary JSON, defaults to summary.json next to index")
    parser.add_argument("--markdown", type=Path, help="report, defaults to README.md next to index")
    args = parser.parse_args()
    index = args.index / "index.jsonl" if args.index.is_dir() else args.index
    result = summarize(index)
    (args.out or index.with_name("summary.json")).write_text(
        json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8",
    )
    (args.markdown or index.with_name("README.md")).write_text(render(result), encoding="utf-8")
    print(f"{result['accepted']}/{result['expected']} valid timed repeats")
    return bool(result["invalid_index_or_receipts"])


if __name__ == "__main__":
    raise SystemExit(main())
