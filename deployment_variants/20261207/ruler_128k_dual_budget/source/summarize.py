"""Recalculate RULER scores, within-model pairs and budget conclusions."""

from collections import Counter
import csv
from datetime import datetime, timezone
from io import StringIO
from itertools import combinations
import math
import random
from pathlib import Path
from statistics import fmean, median
import traceback

from common import BUDGETS, CAP, MODELS, POLICIES, ROOT, atomic, case_path, dataset, hash_file, json_bytes, load, save, validate


N_CASES = 100
BOOTSTRAP_DRAWS = 4000
ORDER = sorted(BUDGETS)
TIMINGS = ("decode_tok_s", "ttft_seconds", "decode_seconds", "elapsed_seconds")
LABELS = {"D": "草稿引导刷新", "F": "目标引导刷新"}
MAIN_FIELDS = (
    "model", "name", "gpu", "gpu_uuid", "policy", "budget", "recent", "remote", "planned", "valid", "missing",
    "invalid", "retrieved_values", "reference_values", "recall_percent", "all_four", "score_0", "score_1", "score_2", "score_3", "score_4", "stop",
    "length", "output_tokens_median", "decode_tok_s_median", "decode_timing_cases", "ttft_seconds_median",
    "decode_seconds_median", "elapsed_seconds_median", "commit_per_round_mean", "commit_per_round_median",
    "accepted_per_round_mean", "rounds_sum", "accepted_sum", "proposed_sum", "initial_selection_requests",
    "generation_refresh_requests", "generation_refreshes", "effective_refresh_requests",
    "post_refresh_rounds_min", "post_refresh_rounds_max", "witnessed_draft_rounds_after_refresh",
    "output_attributed_verify_rounds_after_refresh", "physical_refresh_requests",
)


def describe(values):
    return dict(n=len(values), min=min(values), median=median(values), max=max(values)) if values else dict(
        n=0, min=None, median=None, max=None)


def values(rows, key):
    return [row[key] for row in rows if row[key] is not None]


def median_or_none(items):
    return median(items) if items else None


def check_row(row, device):
    assert row["gpu_name"] == device["gpu"]
    assert row["finish"]["type"] == row["stop_reason"]
    ids = row["output_ids"]
    assert not (set(ids[:-1]) & set(device["eos"]))
    if row["stop_reason"] == "stop":
        assert ids[-1] in device["eos"]
    else:
        assert len(ids) == CAP
    first, output, ttft, elapsed = (row[key] for key in ("first_chunk_tokens", "output_tokens", "ttft_seconds", "elapsed_seconds"))
    assert all(math.isfinite(x) for x in (ttft, elapsed)) and 0 < ttft <= elapsed and 1 <= first <= output
    decode = elapsed - ttft
    speed = (output - first) / decode if output > first and decode > 0 else None
    assert row["decode_tok_s"] == speed
    assert math.isclose(row["commit_per_round"], row["committed_in_decode"] / row["rounds"])
    events = row["refresh"]["events"]
    assert len(events) == row["refresh"]["initial"] + row["refresh"]["decode"]
    assert events[0]["phase"] == "prefill" and events[0]["history"] in (row["prompt_tokens"] - 1, row["prompt_tokens"])
    assert all(event["phase"] == "decode" for event in events[1:])
    assert 0 <= row["post_refresh_rounds_min"] <= row["post_refresh_rounds_max"] <= row["rounds"]
    if not row["refresh"]["decode"]:
        assert row["post_refresh_rounds_max"] == 0
    actual = attributed = None
    if row["model"] == "kda":
        refresh = row["refresh"]
        assert refresh["target_verify_rounds"] == row["rounds"]
        assert refresh["draft_rounds"] - row["rounds"] in (0, 1)
        for index, event in enumerate(events):
            next_count = events[index + 1]["draft_rounds_before"] if index + 1 < len(events) else refresh["draft_rounds"]
            assert 0 <= event["draft_rounds_before"] <= next_count <= refresh["draft_rounds"]
            assert event["draft_rounds_using_selection"] == next_count - event["draft_rounds_before"]
        actual = sum(event["draft_rounds_using_selection"] for event in events[1:])
        attributed = max(0, row["rounds"] - events[1]["draft_rounds_before"]) if len(events) > 1 else 0
        assert actual == refresh["draft_rounds_after_refresh"] and attributed == refresh["rounds_after_refresh"]
        assert attributed == row["post_refresh_rounds_min"] == row["post_refresh_rounds_max"]
    return dict(row, decode_seconds=decode, effective_refresh=row["post_refresh_rounds_min"] > 0,
                witnessed_draft_rounds_after_refresh=actual, output_attributed_verify_rounds_after_refresh=attributed,
                physical_refresh=(actual > 0 if actual is not None else None))


def record(model, budget, policy, case, protocol, device):
    path = case_path(model, budget, policy, case["id"]) / "result.json"
    origin = dict(model=model, budget=budget, policy=policy, id=case["id"], gpu_uuid=device["uuid"],
                  prompt_sha256=case["prompt_sha256_uint32le"], path=str(path.relative_to(ROOT)))
    if not path.is_file():
        return dict(origin, status="missing"), None
    try:
        row = check_row(validate(path, model, budget, policy, case, protocol, device["uuid"]), device)
    except (AssertionError, KeyError, IndexError, OSError, OverflowError, TypeError, ValueError) as error:
        frame = traceback.extract_tb(error.__traceback__)[-1]
        return dict(origin, status="invalid", reason=f"{type(error).__name__} at {frame.name}:{frame.lineno} {error}"), None
    scored = row["score"]
    return dict(origin, status="valid", sha256=hash_file(path), recall_percent=scored["recall_percent"],
                all_four=scored["all_four"], hits=scored["hits"], refresh=row["refresh"],
                **{key: row[key] for key in (*TIMINGS, "prompt_tokens", "output_tokens", "output_sha256", "stop_reason",
                   "first_chunk_tokens", "rounds", "commit_per_round", "accepted", "proposed", "effective_refresh",
                   "post_refresh_rounds_min", "post_refresh_rounds_max", "physical_refresh",
                   "witnessed_draft_rounds_after_refresh", "output_attributed_verify_rounds_after_refresh")}), row


def main_row(model, budget, policy, device, statuses, rows):
    n = len(rows)
    scores = Counter(len(row["score"]["hits"]) for row in rows)
    exits = Counter(row["stop_reason"] for row in rows)
    rounds = sum(row["rounds"] for row in rows)
    proposed = sum(row["proposed"] for row in rows)
    accepted = sum(row["accepted"] for row in rows)
    return dict(model=model, name=device["name"], gpu=device["gpu"], gpu_uuid=device["uuid"], budget=budget,
                policy=policy, recent=budget // 2, remote=budget // 2, planned=N_CASES, valid=n,
                missing=statuses["missing"], invalid=statuses["invalid"],
                retrieved_values=sum(score * count for score, count in scores.items()), reference_values=4 * n,
                recall_percent=100 * sum(score * count for score, count in scores.items()) / (4 * n) if n else None,
                all_four=scores[4], **{f"score_{i}": scores[i] for i in range(5)}, **{k: exits[k] for k in ("stop", "length")},
                **{f"{key}_median": median_or_none(values(rows, key)) for key in (*TIMINGS, "output_tokens", "commit_per_round")},
                decode_timing_cases=len(values(rows, "decode_tok_s")),
                commit_per_round_mean=fmean(row["commit_per_round"] for row in rows) if n else None,
                accepted_per_round_mean=accepted / rounds if rounds else None, rounds_sum=rounds, accepted_sum=accepted,
                proposed_sum=proposed, initial_selection_requests=sum(row["refresh"]["initial"] > 0 for row in rows),
                generation_refresh_requests=sum(row["refresh"]["decode"] > 0 for row in rows),
                generation_refreshes=sum(row["refresh"]["decode"] for row in rows),
                effective_refresh_requests=sum(row["effective_refresh"] for row in rows),
                post_refresh_rounds_min=sum(row["post_refresh_rounds_min"] for row in rows),
                post_refresh_rounds_max=sum(row["post_refresh_rounds_max"] for row in rows),
                physical_refresh_requests=sum(row["physical_refresh"] for row in rows) if n and model == "kda" else None,
                witnessed_draft_rounds_after_refresh=sum(values(rows, "witnessed_draft_rounds_after_refresh")) if n and model == "kda" else None,
                output_attributed_verify_rounds_after_refresh=sum(values(rows, "output_attributed_verify_rounds_after_refresh")) if n and model == "kda" else None)


def first_difference(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)) if len(a) != len(b) else None)


def make_pair(family, pair, a, b):
    assert (a["model"], a["gpu_uuid"], a["id"], a["prompt_sha256"], a["prompt_tokens"], a["protocol_sha256"]) == (
        b["model"], b["gpu_uuid"], b["id"], b["prompt_sha256"], b["prompt_tokens"], b["protocol_sha256"])
    sides = ("output_tokens", "output_sha256", "stop_reason", "commit_per_round", "rounds", "accepted", "proposed",
             "effective_refresh", "post_refresh_rounds_min", "post_refresh_rounds_max", "physical_refresh",
             "witnessed_draft_rounds_after_refresh", "output_attributed_verify_rounds_after_refresh", *TIMINGS)
    candidate = {key: a[key] for key in sides}
    control = {key: b[key] for key in sides}
    candidate.update(config=f'{a["policy"]}{a["budget"]}', recall=a["score"]["recall_percent"], all_four=a["score"]["all_four"],
                     generation_refreshes=a["refresh"]["decode"])
    control.update(config=f'{b["policy"]}{b["budget"]}', recall=b["score"]["recall_percent"], all_four=b["score"]["all_four"],
                   generation_refreshes=b["refresh"]["decode"])
    offset = first_difference(a["output_ids"], b["output_ids"])
    ratios = {metric: candidate[metric] / control[metric]
              if candidate[metric] and control[metric] else None for metric in TIMINGS}
    return dict(model=a["model"], gpu_uuid=a["gpu_uuid"], id=a["id"], family=family, comparison=pair,
                prompt_sha256=a["prompt_sha256"], candidate=candidate, control=control, output_identical=offset is None,
                first_output_difference_zero_based=offset, candidate_over_control=ratios, both_effective_refresh=a["effective_refresh"] and b["effective_refresh"],
                both_physically_read_after_refresh=a["physical_refresh"] is True and b["physical_refresh"] is True,
                recall_delta_pp=candidate["recall"] - control["recall"],
                all_four_delta=int(candidate["all_four"]) - int(control["all_four"]),
                output_tokens_delta=a["output_tokens"] - b["output_tokens"],
                commit_per_round_delta=a["commit_per_round"] - b["commit_per_round"])


def paired_means(rows, label):
    if not rows:
        return None, None
    changes = [(row["recall_delta_pp"], 100 * row["all_four_delta"]) for row in rows]
    recall, four = (tuple(x) for x in zip(*changes))
    if len(set(changes)) == 1:
        return [recall[0], recall[0]], [four[0], four[0]]
    n = len(rows)
    rng = random.Random(label)
    sums = [[], []]
    for _ in range(BOOTSTRAP_DRAWS):
        indices = rng.choices(range(n), k=n)
        for out, vector in zip(sums, (recall, four)):
            out.append(sum(vector[index] for index in indices) / n)
    lo, hi = int(.025 * BOOTSTRAP_DRAWS), int(.975 * BOOTSTRAP_DRAWS) - 1
    for vector in sums:
        vector.sort()
    return tuple([vector[lo], vector[hi]] for vector in sums)


def comparison_stats(rows, label):
    n = len(rows)
    recall_ci, all_four_ci = paired_means(rows, label)
    timings = {}
    for metric in TIMINGS:
        valid = [(row["candidate"][metric], row["control"][metric]) for row in rows
                 if row["candidate"][metric] is not None and row["control"][metric] is not None
                 and min(row["candidate"][metric], row["control"][metric]) > 0]
        ratios = [a / b for a, b in valid]
        timings[metric] = dict(candidate=describe([a for a, _ in valid]), control=describe([b for _, b in valid]),
                               candidate_over_control=describe(ratios), candidate_minus_control=describe([a - b for a, b in valid]))
    shifts = Counter(row["recall_delta_pp"] for row in rows)
    return dict(n=n, output_identical=sum(row["output_identical"] for row in rows), timings=timings,
                recall_delta_pp=fmean(row["recall_delta_pp"] for row in rows) if n else None,
                recall_delta_ci95_pp=recall_ci, recall_shifts_pp={str(delta): hits for delta, hits in sorted(shifts.items())},
                candidate_more=sum(count for delta, count in shifts.items() if delta > 0),
                control_more=sum(count for delta, count in shifts.items() if delta < 0), tied=shifts[0],
                score_disagreements=[dict(id=row["id"], recall_delta_pp=row["recall_delta_pp"],
                                          all_four_delta=row["all_four_delta"])
                                     for row in rows if row["recall_delta_pp"] or row["all_four_delta"]],
                candidate_recall_percent=fmean(row["candidate"]["recall"] for row in rows) if n else None,
                control_recall_percent=fmean(row["control"]["recall"] for row in rows) if n else None,
                candidate_all_four=sum(row["candidate"]["all_four"] for row in rows),
                control_all_four=sum(row["control"]["all_four"] for row in rows),
                all_four_delta_pp=100 * sum(row["all_four_delta"] for row in rows) / n if n else None,
                all_four_delta_ci95_pp=all_four_ci,
                all_four_rescues=sum(row["all_four_delta"] > 0 for row in rows),
                all_four_losses=sum(row["all_four_delta"] < 0 for row in rows),
                output_tokens_delta=describe([row["output_tokens_delta"] for row in rows]),
                commit_per_round_delta=describe([row["commit_per_round_delta"] for row in rows]))


def all_comparisons(model, grouped):
    results, cases = {}, []
    matrix = [("same_budget_policy", (budget, "F"), (budget, "D")) for budget in ORDER]
    matrix += [("same_policy_budget", (small, policy), (large, policy)) for policy in POLICIES
               for small, large in combinations(ORDER, 2)]
    for family, candidate, control in matrix:
        key = f"{candidate[1]}{candidate[0]}/{control[1]}{control[0]}"
        a, b = grouped[candidate], grouped[control]
        pairs = [make_pair(family, key, a[ident], b[ident]) for ident in sorted(a.keys() & b.keys())]
        subsets = {"all": pairs, "output_identical": [row for row in pairs if row["output_identical"]],
                   "effective_refresh": [row for row in pairs if row["both_effective_refresh"]],
                   "physical_draft_after_refresh": [row for row in pairs if row["both_physically_read_after_refresh"]],
                   "output_identical_effective_refresh": [row for row in pairs
                                                          if row["output_identical"] and row["both_effective_refresh"]]}
        results[key] = dict(family=family, **{name: comparison_stats(rows, f"{model}/{key}/{name}")
                                            for name, rows in subsets.items()})
        cases.extend(pairs)
    return results, cases


def historical_32k():
    path = ROOT / "report" / "historical.json"
    if not path.is_file():
        return dict(status="missing", models={})
    history = load(path)["speedbench_32k"]
    models = {}
    for model in MODELS:
        entry = history[model]
        budgets = {}
        for row in entry["budgets"]:
            assert row["all"]["n"] == len(row["pairs"]) == 16
            assert row["effective_both"]["n"] == sum(pair["both_effective"] for pair in row["pairs"])
            subsets = {"all": row["pairs"],
                       "effective_both": [r for r in row["pairs"] if r["both_effective"]],
                       "output_identical": [r for r in row["pairs"] if r["output_identical"]],
                       "effective_and_output_identical": [r for r in row["pairs"] if r["both_effective"] and r["output_identical"]]}
            budgets[str(row["budget"])] = {
                key: dict(row[key],
                          elapsed_F_over_D=describe([r["F"]["end_to_end_seconds"] / r["D"]["end_to_end_seconds"] for r in pairs]),
                          ttft_F_over_D=describe([r["F"]["ttft_seconds"] / r["D"]["ttft_seconds"] for r in pairs]))
                for key, pairs in subsets.items()}
        assert set(budgets) == set(map(str, ORDER))
        models[model] = dict(dataset=entry["dataset"], criterion=entry["criterion"], budgets=budgets)
    return dict(status="verified_archive", evidence_path="report/historical.json", sha256=hash_file(path), models=models)


def recommendation(results, complete):
    if not complete:
        return dict(status="incomplete", shared_budget=None, reason="Requires 800 validated requests on each model")
    evidence = {}
    for small in ORDER[:-1]:
        checks = []
        for model in MODELS:
            for policy in POLICIES:
                for large in (b for b in ORDER if b > small):
                    key = f"{policy}{small}/{policy}{large}"
                    paired = results[model][key]["all"]
                    assert paired["n"] == N_CASES
                    recall, four = paired["recall_delta_ci95_pp"], paired["all_four_delta_ci95_pp"]
                    status = "degradation_supported" if recall[1] < 0 or four[1] < 0 else (
                        "non_inferior" if recall[0] >= 0 and four[0] >= 0 else "unresolved")
                    checks.append(dict(model=model, comparison=key, recall_delta_pp=paired["recall_delta_pp"],
                                       all_four_delta_pp=paired["all_four_delta_pp"], recall_ci95_pp=recall,
                                       all_four_ci95_pp=four, status=status,
                                       score_disagreements=paired["score_disagreements"]))
        statuses = {item["status"] for item in checks}
        status = "degradation_supported" if "degradation_supported" in statuses else (
            "non_inferior" if statuses == {"non_inferior"} else "unresolved")
        evidence[str(small)] = dict(checks=checks, status=status, point_estimates_no_loss=all(
            item["recall_delta_pp"] >= 0 and item["all_four_delta_pp"] >= 0 for item in checks))
    passing = [budget for budget in ORDER[:-1] if evidence[str(budget)]["status"] == "non_inferior"]
    unresolved = [budget for budget in ORDER[:-1] if evidence[str(budget)]["status"] == "unresolved"]
    selective_retest = [budget for budget in unresolved if not passing or budget < min(passing)]
    dynamic = {model: {str(budget): results[model][f"F{budget}/D{budget}"]["effective_refresh"]["n"]
                       for budget in ORDER} for model in MODELS}
    return dict(status="supported" if passing else "unresolved" if unresolved else "degradation_supported_for_all_smaller_budgets",
                shared_budget=min(passing) if passing else None, optional_selective_retest_budgets=selective_retest,
                reference_budget=ORDER[-1], zero_loss_rule="Paired descriptive CI lower endpoints >= 0 pp on both quality measures in both models, both policies, against every larger budget",
                budget_checks=evidence, effective_refresh_pairs=dynamic, policy="undetermined_for_128k" if not any(
                    n > 0 for counts in dynamic.values() for n in counts.values()) else "inspect_effective_refresh_subsets")


def write_csv(path, rows):
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=MAIN_FIELDS, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({key: f"{value:.3f}" if isinstance(value, float) else value for key, value in row.items()})
    atomic(path, stream.getvalue().encode())


def display(value):
    if value is None:
        return "—"
    return f"{value:.3f}" if isinstance(value, float) else str(value)


def report_text(summary, table):
    lines = ["# 128K RULER 草稿 KV 预算消融", "",
             "正式结果使用同模型、同一张 RTX 4090 和同一题的输入 token。正式生成最多 128 个 token，遇 EOS 停止。",
             "D、F 使用相同的草稿初选。只有生成中过了刷新边界且继续起草的题次，才能反映两种刷新策略的差异。", "",
             "| 模型 | 刷新策略 | 草稿预算 | 有效 / 计划 | 缺失 / 无效 | 找回值 / 参考值 | 四值全对 / 有效 | 接受 / 提出 | 解码 tok/s | TTFT 秒 | 整题秒 | 每轮提交（题均） | 生成期刷新题数 | 刷新后验证计入输出题数 |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in table:
        cells = [row["name"], LABELS[row["policy"]], row["budget"], f'{row["valid"]}/{row["planned"]}',
                 f'{row["missing"]}/{row["invalid"]}', f'{row["retrieved_values"]}/{row["reference_values"]}',
                 f'{row["all_four"]}/{row["valid"]}', f'{row["accepted_sum"]}/{row["proposed_sum"]}',
                 row["decode_tok_s_median"], row["ttft_seconds_median"], row["elapsed_seconds_median"],
                 row["commit_per_round_mean"], row["generation_refresh_requests"], row["effective_refresh_requests"]]
        lines.append("| " + " | ".join(map(display, cells)) + " |")
    ling = [row for row in table if row["model"] == "kda" and row["valid"]]
    if ling:
        lines.extend(["", "Ling 的调度器分别记录实际用新选择的草稿轮，以及最终进入输出统计的目标验证轮。",
                      "| 策略与预算 | 实际读轮 | 计入输出的验证轮 |",
                      "|---|---:|---:|"])
        for row in ling:
            lines.append(f'| {LABELS[row["policy"]]} {row["budget"]:,} | {row["witnessed_draft_rounds_after_refresh"]} '
                         f'| {row["output_attributed_verify_rounds_after_refresh"]} |')
    lines.extend(["", "## 配对比较", "",
                  "所有比值均用候选除以对照。吞吐比值大于 1、耗时比值小于 1 表示候选更快。质量差以百分点计，区间来自同题重采样。",
                  "| 模型 | 候选 / 对照 | 配对数 | 输出一致 | 两组刷新后仍有验证输出 | 召回差［95% 区间］ | 全对差［95% 区间］ | 解码吞吐比 | TTFT 比 | 整题耗时比 |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for model, comparisons in summary["comparisons"].items():
        for key, row in comparisons.items():
            stats = row["all"]
            def change(metric):
                interval = stats[f"{metric}_delta_ci95_pp"]
                return f'{display(stats[f"{metric}_delta_pp"])} [{display(interval[0])}, {display(interval[1])}]' if interval else "—"
            cells = [model.upper(), key, stats["n"], stats["output_identical"], row["effective_refresh"]["n"],
                     change("recall"), change("all_four"), stats["timings"]["decode_tok_s"]["candidate_over_control"]["median"],
                     stats["timings"]["ttft_seconds"]["candidate_over_control"]["median"],
                     stats["timings"]["elapsed_seconds"]["candidate_over_control"]["median"]]
            lines.append("| " + " | ".join(map(display, cells)) + " |")
    result = summary["recommendation"]
    lines.extend(["", "## 预算结论", ""])
    if result["status"] == "incomplete":
        lines.append("两模型均达到 800 条有效请求后再判断共享预算。当前数据只用于逐组和同题配对的阶段性描述。")
    elif result["shared_budget"] is not None:
        lines.append(f'最小获支持的共享预算为 **{result["shared_budget"]:,}**。两模型及两策略相对所有更大预算的召回与全对率差值，描述性 95% 区间下端均达到零。')
    elif result["status"] == "unresolved":
        lines.append("当前没有较小预算满足共享标准。至少有一档的配对区间仍同时容许损失与持平，预算排序尚未确定。")
    else:
        lines.append("每个较小预算至少有一个质量比较的配对区间全在零以下。8,192 是最大受测参考档。")
    optional = result.get("optional_selective_retest_budgets", [])
    if optional:
        formatted = "、".join(f"{budget:,}" for budget in optional)
        lines.append(f"如需区分 {formatted} 档的分歧，可以按 `summary.json` 指出的同题配对复查评分与输出。若目标是缩小总体区间，需要追加独立冻结提示。")
    if result.get("policy") == "undetermined_for_128k":
        lines.append("正式短答没有形成双方都在刷新后继续起草的有效配对，无法据此选择 D 或 F。")
    old = summary.get("historical_ruler_kda")
    if old:
        n = old["historical_pairs"]
        old_c, old_d = old["arms"]["C"], old["arms"]["D"]
        lines.extend(["", "## KDA 历史 C4096 / D4096", "",
                      f"原始 {n} 对作答用 NVIDIA 评分器重算，"
                      f"两组召回为 {old_c['official_recall_percent']:.3f}% 和 {old_d['official_recall_percent']:.3f}%，"
                      f"四值全对分别为 {old_c['all_four']}/{n} 和 {old_d['all_four']}/{n}。"
                      f"{old['identical_outputs']}/{n} 对输出 token 一致，"
                      f"生成期刷新 {old['generation_refresh_requests']} 题。"
                      "历史结果用于复核质量，时延来自原租卡。此次 D4096 的正式配对重新在同一张 4090 上计时。"])
    lines.extend(["", "## 32K 工程参照", "",
                  "以下是独立的 SPEED-Bench 32K 历史结果，使用更长的自然生成。有效子集要求 D 和 F 各有刷新事件，且事件之后还能核实至少五个已提交 token。",
                  "| 模型 | 预算 | 全量配对数 | 全量 F/D 解码倍数 | 全量 F/D 整题耗时比 | 有效刷新配对数 | 有效子集 F/D 解码倍数 | 有效子集 F/D 整题耗时比 |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for model, archive in summary["historical_32k"]["models"].items():
        for budget, pair in archive["budgets"].items():
            cells = [model.upper(), budget]
            for scope in ("all", "effective_both"):
                stats = pair[scope]
                cells += [stats["n"], stats["decode_speedup_F_over_D"].get("median"), stats["elapsed_F_over_D"]["median"]]
            lines.append("| " + " | ".join(map(display, cells)) + " |")
    lines.extend(["", "`main.csv` 为正式汇总。`paired.jsonl` 保存每个比较的逐题记录。`cases.jsonl` 保留完整计划及每条有效、缺失或无效状态。`summary.json` 含配对子集、各指标方向和预算判断依据。"])
    return "\n".join(lines) + "\n"


def main():
    config = load(ROOT / "config.json")
    frozen = load(ROOT / "protocol.json")
    protocol = hash_file(ROOT / "protocol.json")
    assert frozen["config"] == config and frozen["planned"] == len(MODELS) * len(ORDER) * len(POLICIES) * N_CASES
    table, exported, pairs = [], [], []
    comparisons = {}
    closure = {}
    for model in MODELS:
        home, _, cases = dataset(model)
        assert len(cases) == N_CASES and hash_file(home / "manifest.json") == frozen["inputs"][model]
        device = config["models"][model]
        grouped = {}
        for budget in ORDER:
            for policy in POLICIES:
                rows, statuses = {}, Counter()
                for ident, case in sorted(cases.items()):
                    receipt, certified = record(model, budget, policy, case, protocol, device)
                    statuses[receipt["status"]] += 1
                    exported.append(receipt)
                    if certified is not None:
                        rows[ident] = certified
                grouped[budget, policy] = rows
                table.append(main_row(model, budget, policy, device, statuses, list(rows.values())))
        comparisons[model], model_pairs = all_comparisons(model, grouped)
        pairs.extend(model_pairs)
        route = ROOT / "controls" / model / "current.json"
        state = load(route) if route.is_file() else {}
        counts = Counter(row["status"] for row in exported if row["model"] == model)
        expected = N_CASES * len(ORDER) * len(POLICIES)
        owner_file = route.with_name("owner.current")
        owner = Path(owner_file.read_text().strip()) if owner_file.is_file() else None
        owner_exit = owner / "exit.code" if owner else None
        code = int(owner_exit.read_text().strip()) if owner_exit and owner_exit.is_file() else None
        closure[model] = dict(planned=expected, **{key: counts[key] for key in ("valid", "missing", "invalid")},
                              active=state.get("active"), driver_errors=state.get("errors", []),
                              all_valid=counts["valid"] == expected, owner_exit=code)
    complete = all(row["all_valid"] and row["active"] is False and row["owner_exit"] == 0 for row in closure.values())
    history = ROOT / "report" / "historical.json"
    historical_ruler_kda = (load(history)["ruler_128k_kda_cd4096"] if history.is_file() else None)
    if historical_ruler_kda:
        historical_ruler_kda = {key: item for key, item in historical_ruler_kda.items() if key != "rows"}
    summary = dict(checked=datetime.now(timezone.utc).isoformat(), protocol_sha256=protocol,
                   complete=complete, planned=len(exported), valid=sum(row["valid"] for row in closure.values()),
                   models=closure, comparisons=comparisons, recommendation=recommendation(comparisons, complete),
                   historical_32k=historical_32k(), historical_ruler_kda=historical_ruler_kda, main=table,
                   statistical_method=dict(pairing="Same model, GPU UUID, question and prompt hash",
                                           output_equal="Identical output token sequence",
                                           effective_refresh="Both arms have at least one output-attributed verification round after refresh (KDA exact, GDN conservative bound)",
                                           physical_draft_after_refresh="Both arms witnessed at least one draft read after refresh, including a terminal overlapping draft; instrumented only on KDA",
                                           intervals=f"{BOOTSTRAP_DRAWS} fixed-seed paired question bootstrap percentile draws, descriptive, unadjusted"))
    report = ROOT / "report"
    write_csv(report / "main.csv", table)
    atomic(report / "cases.jsonl", b"".join(map(json_bytes, exported)))
    atomic(report / "paired.jsonl", b"".join(map(json_bytes, pairs)))
    save(report / "summary.json", summary)
    atomic(report / "report.md", report_text(summary, table).encode())
    print(f'{summary["valid"]}/{summary["planned"]} valid formal requests across the two models. {report}')


if __name__ == "__main__":
    main()
