"""Aggregate verified MTP hidden/history interventions on paired forced prefixes."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
from random import Random
import re
from statistics import mean


PRECISIONS = ("fp", "lq")
DEPTH = 3
CELLS = tuple(product(PRECISIONS, repeat=3))  # target, hidden, history
BASELINE_CELLS = tuple((target, source, source) for target, source in product(PRECISIONS, repeat=2))
DESIGNS = {
    "h_lq_minus_fp_at_fp_history": (((1, "lq", "fp"), (-1, "fp", "fp")), True),
    "h_lq_minus_fp_at_lq_history": (((1, "lq", "lq"), (-1, "fp", "lq")), True),
    "history_lq_minus_fp_at_fp_h": (((1, "fp", "lq"), (-1, "fp", "fp")), True),
    "history_lq_minus_fp_at_lq_h": (((1, "lq", "lq"), (-1, "lq", "fp")), True),
    "native_lq_minus_fp": (((1, "lq", "lq"), (-1, "fp", "fp")), True),
    "h_history_interaction": (
        ((1, "lq", "lq"), (-1, "fp", "lq"), (-1, "lq", "fp"), (1, "fp", "fp")), False),
    "h_symmetric": (
        ((0.5, "lq", "fp"), (-0.5, "fp", "fp"), (0.5, "lq", "lq"), (-0.5, "fp", "lq")), False),
    "history_symmetric": (
        ((0.5, "fp", "lq"), (-0.5, "fp", "fp"), (0.5, "lq", "lq"), (-0.5, "lq", "fp")), False),
}
METRICS = ("first_hit", "committed", "accept_through_2", "accept_through_3")


@dataclass(frozen=True)
class Observation:
    proposed: tuple[int, ...]
    target_top1: tuple[int, ...]
    accepted: int
    verification: str = "direct"
    positions_sha256: str | None = None
    last_refresh: int | None = None

    def values(self):
        return (int(self.accepted >= 1), self.accepted + 1,
                int(self.accepted >= 2), int(self.accepted >= 3))


def digest_field(value, label):
    if not isinstance(value, str) or re.fullmatch("[0-9a-f]{64}", value) is None:
        raise ValueError(f"{label} must be a SHA-256 digest")
    return value


def prefix_key(row):
    case, length = row["request_id"], row["prefix_tokens"]
    if not isinstance(case, str) or not case or type(length) is not int or length < 1:
        raise ValueError("expected a nonempty request ID and positive prefix length")
    return case, length, digest_field(row["prefix_sha256"], "prefix_sha256")


def matching_count(proposed, target_top1):
    for index, (candidate, prediction) in enumerate(zip(proposed, target_top1)):
        if candidate != prediction:
            return index
    return min(len(proposed), len(target_top1))


def parse_observation(row):
    proposed, top1 = row["proposed"], row["target_top1"]
    verification = row.get("verification", "direct" if len(top1) == DEPTH + 1 else "causal")
    if verification not in ("direct", "causal"):
        raise ValueError("verification must be direct or causal")
    if len(proposed) != DEPTH or not 1 <= len(top1) <= DEPTH + 1:
        raise ValueError("row must retain three drafts and at least one target top-1 prediction")
    if verification == "direct" and len(top1) != DEPTH + 1:
        raise ValueError("direct verification must retain four target top-1 predictions")
    if any(type(token) is not int or token < 0 for token in (*proposed, *top1)):
        raise ValueError("invalid token ID")
    accepted = row["accepted"]
    if type(accepted) is not int or accepted != matching_count(proposed, top1):
        raise ValueError("observed acceptance disagrees with the contiguous greedy prefix")
    if accepted < DEPTH and len(top1) <= accepted:
        raise ValueError("causal observations must retain the target prediction at the first rejection")
    if row.get("committed_if_unforced", accepted + 1) != accepted + 1:
        raise ValueError("committed_if_unforced must contain accepted drafts plus one target token")
    if row.get("ignore_eos") is False:
        raise ValueError("this summary requires the original ignore_eos=True diagnostic protocol")
    position_hash = row.get("positions_sha256")
    if position_hash is not None:
        digest_field(position_hash, "positions_sha256")
    refresh = row.get("last_refresh")
    if refresh is not None and (type(refresh) is not int or refresh < 0):
        raise ValueError("last_refresh must be null or a nonnegative logical position")
    return Observation(tuple(proposed), tuple(top1), accepted, verification, position_hash, refresh)


def iter_rows(path, receipts):
    digest = sha256()
    n_rows = 0
    with path.open("rb") as stream:
        for number, line in enumerate(stream, 1):
            digest.update(line)
            if line.strip():
                n_rows += 1
                yield number, json.loads(line)
    receipts.append(dict(path=str(path), rows=n_rows, sha256=digest.hexdigest()))


def read_current(paths):
    groups = defaultdict(lambda: defaultdict(dict))
    failures, receipts = [], []
    for path in paths:
        for number, row in iter_rows(path, receipts):
            try:
                strategy = row["strategy"]
                policy = row.get("position_policy", "native")
                if strategy not in ("B", "F") or policy not in ("native", "common"):
                    raise ValueError("unrecognized strategy or position policy")
                if strategy == "B" and policy != "native":
                    raise ValueError("full history uses the native position policy")
                key = prefix_key(row)
                cell = (row["target"], row["h"], row["history"])
                if cell not in CELLS:
                    raise ValueError("invalid precision in (target, h, history)")
                slots = groups[f"{strategy}/{policy}"][key]
                if row.get("status", "ok") != "ok":
                    failures.append(dict(file=str(path), line=number, group=f"{strategy}/{policy}",
                                         prefix=key, cell=cell, error=row.get("error", row["status"])))
                    continue
                observation = parse_observation(row)
                if cell in slots and slots[cell] != observation:
                    raise ValueError("conflicting results for an identical experimental cell")
                slots[cell] = observation
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"{path}:{number}: {error}") from error
    return groups, failures, receipts


def read_baseline(root):
    baseline = defaultdict(dict)
    receipts = []
    for target, source, _ in BASELINE_CELLS:
        path = root / f"{target}-{source}" / "acceptance.jsonl"
        for number, row in iter_rows(path, receipts):
            try:
                if (row["target"], row["draft"]) != (target, source):
                    raise ValueError("row precision does not match its archived arm")
                key = prefix_key(row)
                cell = (target, source, source)
                if cell in baseline[key]:
                    raise ValueError("duplicate archived cell")
                baseline[key][cell] = parse_observation(row)
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"{path}:{number}: {error}") from error
        manifest = json.loads((path.parent / "manifest.json").read_bytes())
        proof = json.loads((path.parent / "replay-proof.json").read_bytes())
        if (manifest["strategy"], manifest["context"], manifest["batch"]) != ("B", 32768, 32):
            raise ValueError("archive was not produced by the full-history batch-32 protocol")
        if manifest["config"]["speculative_config"]["num_speculative_tokens"] != DEPTH:
            raise ValueError("archive proposal depth differs")
        receipts[-1].update(manifest_sha256=sha256((path.parent / "manifest.json").read_bytes()).hexdigest(),
                            reference_sha256=proof["reference_sha256"])
    if len(baseline) != 2496 or len({key[0] for key in baseline}) != 32:
        raise ValueError("expected 2,496 original prefixes from 32 prompts")
    if not all(len(cells) == 4 for cells in baseline.values()):
        raise ValueError("archived four-cell coverage is incomplete")
    if len({receipt["reference_sha256"] for receipt in receipts}) != 1:
        raise ValueError("archived arms refer to distinct forced continuations")
    return baseline, receipts


def describe(observations):
    distribution = Counter(item.accepted for item in observations)
    verification = Counter(item.verification for item in observations)
    n = sum(distribution.values())
    return dict(prefixes=n, mean_committed=mean(item.accepted + 1 for item in observations) if n else None,
                first_hit_count=n - distribution[0],
                first_hit_rate=(n - distribution[0]) / n if n else None,
                first_rejection_count=distribution[0],
                first_rejection_rate=distribution[0] / n if n else None,
                accept_through_position_rates=[
                    sum(distribution[depth] for depth in range(position, DEPTH + 1)) / n if n else None
                    for position in range(1, DEPTH + 1)],
                accepted_draft_count={str(i): distribution[i] for i in range(DEPTH + 1)},
                verification_coverage={mode: verification[mode] for mode in ("direct", "causal")})


def baseline_report(baseline, receipts, current):
    report = dict(prefixes=len(baseline), prompts=len({key[0] for key in baseline}), sources=receipts,
                  cells={"/".join((target, h)): describe([cells[target, h, h] for cells in baseline.values()])
                         for target, h, _ in BASELINE_CELLS})
    if current is None:
        return report
    comparison = {}
    for cell in BASELINE_CELLS:
        mismatches = Counter()
        examples = []
        compared = 0
        compared_top1_positions = 0
        missing = 0
        for key, archive in baseline.items():
            observation = current.get(key, {}).get(cell)
            if observation is None:
                missing += 1
                continue
            compared += 1
            expected = archive[cell]
            fields = [name for name in ("proposed", "accepted")
                      if getattr(expected, name) != getattr(observation, name)]
            common_positions = min(len(observation.target_top1), len(expected.target_top1))
            compared_top1_positions += common_positions
            if observation.target_top1[:common_positions] != expected.target_top1[:common_positions]:
                fields.append("target_top1")
            mismatches.update(fields)
            if fields and len(examples) < 8:
                examples.append(dict(prefix=key, fields=fields, original=list(expected.proposed),
                                     current=list(observation.proposed)))
        comparison["/".join(cell)] = dict(
            compared=compared, missing=missing, compared_top1_positions=compared_top1_positions,
            mismatches=dict(mismatches), examples=examples)
    report["reproduction"] = comparison
    return report


def cluster_resamples(per_prompt, counts, reps, seed):
    """Resample prompt clusters, retaining all their paired prefixes."""
    n = len(per_prompt)
    if n < 2 or not reps:
        return [None] * len(per_prompt[0])
    rng = Random(seed)
    draws = [[] for _ in per_prompt[0]]
    for _ in range(reps):
        picked = Counter(rng.randrange(n) for _ in range(n))
        count = sum(counts[i] * multiplicity for i, multiplicity in picked.items())
        for column, column_draws in enumerate(draws):
            column_draws.append(sum(per_prompt[i][column] * multiplicity
                                    for i, multiplicity in picked.items()) / count)
    intervals = []
    for values in draws:
        values.sort()
        intervals.append([values[round(0.025 * (reps - 1))], values[round(0.975 * (reps - 1))]])
    return intervals


def contrast_report(paired, reps, seed):
    by_prompt = defaultdict(list)
    for key, cells in paired:
        by_prompt[key[0]].append(cells)
    if not by_prompt:
        return {}
    result = {}
    for target in PRECISIONS:
        columns = [(effect, metric) for effect in DESIGNS for metric in METRICS]
        prompt_arrays, prompt_counts = [], []
        flips = defaultdict(Counter)
        for cells_by_prefix in by_prompt.values():
            sums = [0] * len(columns)
            for cells in cells_by_prefix:
                values = {(h, kv): cells[target, h, kv].values()
                          for h, kv in product(PRECISIONS, repeat=2)}
                for c, (name, metric) in enumerate(columns):
                    terms, directed = DESIGNS[name]
                    k = METRICS.index(metric)
                    sums[c] += sum(sign * values[h, kv][k] for sign, h, kv in terms)
                    if directed and k == 0:
                        (_, h1, kv1), (_, h0, kv0) = terms
                        before, after = values[h0, kv0][k], values[h1, kv1][k]
                        flips[name]["hit_to_reject"] += int(before and not after)
                        flips[name]["reject_to_hit"] += int(not before and after)
            prompt_arrays.append(sums)
            prompt_counts.append(len(cells_by_prefix))
        intervals = cluster_resamples(prompt_arrays, prompt_counts, reps, seed)
        effects = defaultdict(dict)
        for index, (effect, metric) in enumerate(columns):
            effects[effect][metric] = dict(
                difference=sum(array[index] for array in prompt_arrays) / len(paired),
                interval_95_prompt_cluster=intervals[index])
        for effect, transitions in flips.items():
            effects[effect]["first_hit_transitions"] = dict(transitions)
        result[target] = dict(effects)
    return result


def deployed_native_gap(paired, reps, seed):
    by_prompt = defaultdict(list)
    hit_to_reject = reject_to_hit = 0
    for key, cells in paired:
        fp, lq = [cells[source, source, source].values() for source in PRECISIONS]
        hit_to_reject += int(fp[0] and not lq[0])
        reject_to_hit += int(not fp[0] and lq[0])
        by_prompt[key[0]].append([right - left for left, right in zip(fp, lq)])
    if not by_prompt:
        return {}
    totals = [list(map(sum, zip(*rows))) for rows in by_prompt.values()]
    counts = [len(rows) for rows in by_prompt.values()]
    intervals = cluster_resamples(totals, counts, reps, seed)
    metrics = {
        metric: dict(difference=sum(prompt[k] for prompt in totals) / len(paired),
                     interval_95_prompt_cluster=intervals[k])
        for k, metric in enumerate(METRICS)
    }
    return dict(metrics=metrics, first_hit_transitions=dict(hit_to_reject=hit_to_reject,
                                                           reject_to_hit=reject_to_hit))


def common_position_effect(native, common, reps, seed):
    """Change only the ordered positions used with the actual LQ h and LQ KV."""
    cell = ("lq", "lq", "lq")
    by_prompt = defaultdict(list)
    transitions = Counter()
    for key in sorted(native.keys() & common.keys()):
        if cell not in native[key] or cell not in common[key]:
            continue
        before, after = native[key][cell].values(), common[key][cell].values()
        by_prompt[key[0]].append([new - old for old, new in zip(before, after)])
        transitions["hit_to_reject"] += int(before[0] and not after[0])
        transitions["reject_to_hit"] += int(not before[0] and after[0])
    if not by_prompt:
        return {}
    totals = [list(map(sum, zip(*rows))) for rows in by_prompt.values()]
    counts = [len(rows) for rows in by_prompt.values()]
    intervals = cluster_resamples(totals, counts, reps, seed)
    n = sum(counts)
    return dict(prefixes=n, prompts=len(by_prompt), first_hit_transitions=dict(transitions),
                metrics={metric: dict(difference=sum(prompt[i] for prompt in totals) / n,
                                      interval_95_prompt_cluster=intervals[i])
                         for i, metric in enumerate(METRICS)})


def protocol_checks(paired, group_name):
    errors = Counter()
    examples = defaultdict(list)
    positions = Counter()

    def fail(label, key, **data):
        errors[label] += 1
        if len(examples[label]) < 8:
            examples[label].append(dict(prefix=key, **data))

    for key, cells in paired:
        for h, kv in product(PRECISIONS, repeat=2):
            fp, lq = cells["fp", h, kv], cells["lq", h, kv]
            if fp.proposed != lq.proposed:
                fail("proposal_changed_between_targets", key, h=h, history=kv)
        for target in PRECISIONS:
            for left, right in combinations((cells[target, h, kv]
                                              for h, kv in product(PRECISIONS, repeat=2)), 2):
                identical = 1 + matching_count(left.proposed, right.proposed)
                identical = min(identical, len(left.target_top1), len(right.target_top1))
                if left.target_top1[:identical] != right.target_top1[:identical]:
                    fail("same_target_causal_prediction_changed", key, target=target,
                         same_top1_prefix_expected=identical)
        if group_name.startswith("F/"):
            by_history = {kv: [cells[t, h, kv] for t, h in product(PRECISIONS, repeat=2)]
                          for kv in PRECISIONS}
            all_hashes = [row.positions_sha256 for rows in by_history.values() for row in rows]
            if any(digest is None for digest in all_hashes):
                positions["missing_position_receipt"] += 1
                if group_name == "F/common":
                    fail("common_position_receipt_missing", key)
                continue
            if any(len({r.positions_sha256 for r in rows}) > 1 for rows in by_history.values()):
                fail("selected_positions_changed_within_history", key)
                continue
            for kv, rows in by_history.items():
                if len({r.last_refresh for r in rows}) > 1:
                    fail("refresh_changed_within_history", key, history=kv)
            differs = len(set(all_hashes)) > 1
            positions["native_positions_differ" if differs else "positions_equal_between_histories"] += 1
            if group_name == "F/common" and differs:
                fail("common_positions_differ", key)
    return dict(errors=dict(errors), examples=dict(examples), selected_history_coverage=dict(positions))


def render_markdown(report):
    names = {"fp": "FP32", "lq": "LeapQuant"}
    effect_names = {
        "h_lq_minus_fp_at_fp_history": "固定 FP32 历史，只换隐藏向量",
        "h_lq_minus_fp_at_lq_history": "固定 LeapQuant 历史，只换隐藏向量",
        "history_lq_minus_fp_at_fp_h": "固定 FP32 隐藏向量，只换历史",
        "history_lq_minus_fp_at_lq_h": "固定 LeapQuant 隐藏向量，只换历史",
        "native_lq_minus_fp": "两套原生组合",
        "h_history_interaction": "隐藏向量与历史交互项",
        "h_symmetric": "隐藏向量的两个条件均值",
        "history_symmetric": "历史的两个条件均值",
    }
    titles = {"B/native": "完整草稿", "F/native": "目标引导 2K 原生选位",
              "F/common": "目标引导 2K 共同选位"}
    lines = ["# GDN 同前缀 MTP 回放", "",
             "每轮提交量是线上验收可以提交的草稿数加一个目标 token。"
             "逐步回放用存档 token 对齐前缀。", ""]
    for name, group in report["groups"].items():
        n = group["paired_prefixes"]
        lines.extend([f"## {titles[name]}", "",
                      f"{group['paired_prompts']} 条提示，{n:,} 个完整配对前缀。", ""])
        if not n:
            continue
        lines.extend([
            "| 当前隐藏向量 | 历史草稿 KV | FP32 首枚 | FP32 每轮 | FP32 连续至第 2 / 3 枚 | "
            "LeapQuant 首枚 | LeapQuant 每轮 | LeapQuant 连续至第 2 / 3 枚 |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ])
        for h, kv in product(PRECISIONS, repeat=2):
            row = [names[h], names[kv]]
            for target in PRECISIONS:
                m = group["cell_metrics"][f"{target}/{h}/{kv}"]
                _, depth_2, depth_3 = m["accept_through_position_rates"]
                row.extend([f"{m['first_hit_rate']:.2%}", f"{m['mean_committed']:.3f}",
                            f"{depth_2:.2%} / {depth_3:.2%}"])
            lines.append("| " + " | ".join(row) + " |")
        pos = group["protocol"]["selected_history_coverage"]
        if pos:
            lines.extend(["", (
                f"选位相同 {pos.get('positions_equal_between_histories', 0):,} 个，"
                f"相异 {pos.get('native_positions_differ', 0):,} 个，"
                f"缺少选位收据 {pos.get('missing_position_receipt', 0):,} 个。")])
        native = group["native_deployment_lq_minus_fp"]["metrics"]
        gap_label = ("统一使用 FP32 的选位时" if name == "F/common" else "两套原生部署相比")
        lines.extend(["", (
            f"{gap_label}，LeapQuant 的首枚命中率变化 "
            f"{native['first_hit']['difference'] * 100:+.3f} 个百分点，"
            f"每轮提交变化 {native['committed']['difference']:+.3f}。")])
        lines.extend(["", "配对差值按 LeapQuant 来源减 FP32 来源。"
                      "括号为按提示重采样的 95% 区间。", "",
                      "| 目标 | 配对变化 | 首枚变化，百分点 | 每轮提交变化 | 命中变拒绝 | 拒绝变命中 |",
                      "|---|---|---:|---:|---:|---:|"])
        for target in PRECISIONS:
            for effect, metric in group["paired_effects"][target].items():
                display = []
                for key, factor in (("first_hit", 100), ("committed", 1)):
                    m = metric[key]
                    interval = m["interval_95_prompt_cluster"]
                    value = f"{m['difference'] * factor:+.3f}"
                    if interval is not None:
                        value += f" [{interval[0] * factor:+.3f}, {interval[1] * factor:+.3f}]"
                    display.append(value)
                transitions = metric.get("first_hit_transitions", {})
                label = ("同源隐藏向量与历史" if name == "F/common" and effect == "native_lq_minus_fp"
                         else effect_names[effect])
                row = [names[target], label, *display,
                       str(transitions.get("hit_to_reject", "—")),
                       str(transitions.get("reject_to_hit", "—"))]
                lines.append("| " + " | ".join(row) + " |")
        lines.append("")
    if comparison := report.get("F_common_minus_native_on_lq"):
        lines.extend(["## 只换选中的位置", "",
                      f"固定 LeapQuant 目标、隐藏向量和历史 KV，覆盖 {comparison['prefixes']:,} 个前缀。"
                      "差值按 FP32 选位减 LeapQuant 原生选位。", "",
                      "| 指标 | 配对差值 | 提示级 95% 区间 |",
                      "|---|---:|---:|"])
        for key, title, scale in (("first_hit", "首枚命中率，百分点", 100),
                                  ("committed", "每轮提交 token", 1)):
            metric = comparison["metrics"][key]
            interval = metric["interval_95_prompt_cluster"]
            bounds = "—" if interval is None else f"[{interval[0]*scale:+.3f}, {interval[1]*scale:+.3f}]"
            lines.append(f"| {title} | {metric['difference']*scale:+.3f} | {bounds} |")
        lines.append("")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="*", help="Verified cell JSONL files")
    parser.add_argument("--old-baseline", type=Path, help="Existing pro6000_gdn_acceptance result directory")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--markdown", type=Path, help="Render the paired tables in Chinese")
    parser.add_argument("--reps", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=20261207)
    parser.add_argument("--expect", action="append", choices=("B/native", "F/native", "F/common"), default=[])
    parser.add_argument("--expected-prefixes", type=int)
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    if not args.inputs and args.old_baseline is None:
        parser.error("supply input rows or the old baseline directory")
    if args.reps < 0 or args.expected_prefixes is not None and args.expected_prefixes < 1:
        parser.error("invalid resampling or coverage count")
    rows, failures, receipts = read_current(args.inputs)
    report = dict(
        estimand="greedy drafts accepted plus one target token, before the forced replay advance",
        bootstrap=dict(unit="prompt", draws=args.reps, seed=args.seed),
        inputs=receipts, failure_rows=failures, groups={})
    errors = len(failures)
    for name in sorted(set(rows) | set(args.expect)):
        by_prefix = rows[name]
        paired = [(key, cells) for key, cells in sorted(by_prefix.items()) if len(cells) == len(CELLS)]
        prefix_hashes = defaultdict(set)
        for case, length, digest in by_prefix:
            prefix_hashes[case, length].add(digest)
        conflicts = sum(len(hashes) > 1 for hashes in prefix_hashes.values())
        checks = protocol_checks(paired, name)
        missing = {"/".join(cell): sum(cell not in cells for cells in by_prefix.values())
                   for cell in CELLS}
        coverage_ok = args.expected_prefixes is None or len(paired) == args.expected_prefixes
        errors += (sum(missing.values()) + conflicts + sum(checks["errors"].values()) +
                   int(not paired) + int(not coverage_ok))
        report["groups"][name] = dict(
            distinct_prefixes=len(by_prefix), paired_prefixes=len(paired),
            paired_prompts=len({key[0] for key, _ in paired}), incomplete_by_cell=missing,
            conflicting_prefix_hashes=conflicts, expected_coverage_met=coverage_ok, protocol=checks,
            cell_metrics={"/".join(cell): describe([obs[cell] for _, obs in paired]) for cell in CELLS},
            paired_effects=contrast_report(paired, args.reps, args.seed),
            native_deployment_lq_minus_fp=deployed_native_gap(paired, args.reps, args.seed))
    if args.old_baseline:
        baseline, old_receipts = read_baseline(args.old_baseline)
        archived = baseline_report(baseline, old_receipts, rows.get("B/native"))
        report["archived_B"] = archived
        for result in archived.get("reproduction", {}).values():
            errors += result["missing"] + sum(result["mismatches"].values())
    if "F/native" in rows and "F/common" in rows:
        report["F_common_minus_native_on_lq"] = common_position_effect(
            rows["F/native"], rows["F/common"], args.reps, args.seed)
    report["validation_errors"] = errors
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    if args.markdown:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(render_markdown(report))
    return 2 if args.strict and errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
