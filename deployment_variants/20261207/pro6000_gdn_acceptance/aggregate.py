"""Compare the FP32 and LeapQuant target/draft cross on identical prefixes."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re
from statistics import mean, median


DEPTH = 3
ARMS = ("fp/fp", "fp/lq", "lq/fp", "lq/lq")


def matching_prefix(left, right):
    for index, (x, y) in enumerate(zip(left, right)):
        if x != y:
            return index
    return min(len(left), len(right))


@dataclass(frozen=True)
class Cell:
    proposed: tuple
    top1: tuple
    margins: tuple = ()
    proposal_gaps: tuple = ()
    generated_tokens: int | None = None
    target_phase: int | None = None

    @property
    def accepted(self):
        return matching_prefix(self.proposed, self.top1)


def token_ids(row, field, width):
    values = row[field]
    if not isinstance(values, list) or len(values) != width:
        raise ValueError(f"{field} must have {width} token IDs")
    if any(type(value) is not int or value < 0 for value in values):
        raise ValueError(f"{field} contains a malformed token ID")
    return tuple(values)


def optional_gaps(row, field, width):
    values = row.get(field, [])
    if (not isinstance(values, list) or len(values) not in (0, width) or
            any(type(v) not in (int, float) or not isfinite(v) or v < 0 for v in values)):
        raise ValueError(f"{field} must be empty or have {width} finite nonnegative values")
    return tuple(values)


def parse(row):
    request, length, digest = (row[k] for k in ("request_id", "prefix_tokens", "prefix_sha256"))
    if not isinstance(request, str) or not request:
        raise ValueError("request_id must be a nonempty string")
    if type(length) is not int or length < 0:
        raise ValueError("prefix_tokens must be a nonnegative integer")
    if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
        raise ValueError("prefix_sha256 must be a lowercase SHA-256")
    arm = f"{row['target']}/{row['draft']}"
    if arm not in ARMS:
        raise ValueError("target and draft must each be fp or lq")
    generated, phase = row.get("generated_tokens"), row.get("target_phase")
    if generated is not None and (type(generated) is not int or not 0 <= generated <= length):
        raise ValueError("generated_tokens must be a nonnegative integer no larger than prefix_tokens")
    if phase is not None and (type(phase) is not int or not 0 <= phase < 16):
        raise ValueError("target_phase must be an integer in [0, 15]")
    cell = Cell(token_ids(row, "proposed", DEPTH), token_ids(row, "target_top1", DEPTH + 1),
                optional_gaps(row, "target_top1_margin", DEPTH + 1),
                optional_gaps(row, "target_minus_proposed", DEPTH), generated, phase)
    if "accepted" in row and (type(row["accepted"]) is not int or row["accepted"] != cell.accepted):
        raise ValueError("observed acceptance differs from the greedy matching prefix")
    return (request, length, digest), arm, cell


def read_cells(paths):
    rows = defaultdict(dict)
    sources = []
    repeated = 0
    for path in paths:
        digest = sha256()
        count = 0
        with path.open("rb") as stream:
            for line_number, line in enumerate(stream, 1):
                digest.update(line)
                if not line.strip():
                    continue
                try:
                    prefix, arm, cell = parse(json.loads(line))
                    existing = rows[prefix].get(arm)
                    if existing is not None and cell != existing:
                        raise ValueError(f"conflicting output for prefix {prefix} and {arm}")
                except (KeyError, TypeError, ValueError) as error:
                    raise ValueError(f"{path}:{line_number}: {error}") from error
                repeated += int(existing is not None)
                rows[prefix][arm] = cell
                count += 1
        sources.append({"path": str(path), "rows": count, "sha256": digest.hexdigest()})
    return rows, sources, repeated


def cell_summary(cells):
    count = len(cells)
    depth_histogram = Counter(cell.accepted for cell in cells)
    return dict(
        prefixes=count,
        mean_accepted=mean(cell.accepted for cell in cells) if count else None,
        mean_committed=mean(cell.accepted + 1 for cell in cells) if count else None,
        accepted_depth_counts={str(d): depth_histogram[d] for d in range(DEPTH + 1)},
        acceptance_by_position=[
            dict(position=p + 1,
                 reached=sum(n for d, n in depth_histogram.items() if d >= p),
                 accepted=sum(n for d, n in depth_histogram.items() if d > p),
                 first_rejection=depth_histogram[p])
            for p in range(DEPTH)
        ],
    )


def effects(accepted):
    ff, fl, lf, ll = (accepted[arm] for arm in ARMS)
    return dict(
        native_lq_minus_fp=ll - ff,
        target_change_with_fp_draft=lf - ff,
        target_change_with_lq_draft=ll - fl,
        draft_change_with_fp_target=fl - ff,
        draft_change_with_lq_target=ll - lf,
        target_symmetric=((lf - ff) + (ll - fl)) / 2,
        draft_symmetric=((fl - ff) + (ll - lf)) / 2,
        interaction=ll - lf - fl + ff,
    )


def mean_effects(prefixes):
    measured = [effects({arm: cell.accepted for arm, cell in cells.items()})
                for _, cells in prefixes]
    return {key: mean(row[key] for row in measured) if measured else None
            for key in effects({arm: 0 for arm in ARMS})}


def phase_summary(prefixes):
    grouped = defaultdict(list)
    boundary = defaultdict(list)
    inconsistent_records = 0
    different_from_counter_formula = 0
    inferred_prefixes = 0
    for prefix, cells in prefixes:
        generated = {cell.generated_tokens for cell in cells.values()
                     if cell.generated_tokens is not None}
        phases = {cell.target_phase for arm, cell in cells.items()
                  if arm.startswith("lq/") and cell.target_phase is not None}
        if len(generated) > 1 or len(phases) > 1:
            inconsistent_records += 1
            continue
        gen_count = next(iter(generated), None)
        formula = (gen_count - 1) % 16 if gen_count is not None and gen_count > 0 else None
        observed = next(iter(phases), None)
        if observed is not None and formula is not None:
            different_from_counter_formula += int(observed != formula)
        inferred_prefixes += int(observed is None and formula is not None)
        phase = observed if observed is not None else formula
        if phase is None:
            continue
        grouped[phase].append((prefix, cells))
        boundary["before_boundary" if phase + DEPTH + 1 < 16 else "reaches_boundary"].append((prefix, cells))
    return dict(
        definition="W16 clock before the four-position verification; reported LQ clock or (generated_tokens - 1) % 16",
        inferred_prefixes=inferred_prefixes, inconsistent_records=inconsistent_records,
        reported_clock_differs_from_formula=different_from_counter_formula,
        by_phase={str(k): dict(prefixes=len(v), **mean_effects(v)) for k, v in sorted(grouped.items())},
        by_boundary={k: dict(prefixes=len(v), **mean_effects(v)) for k, v in boundary.items()},
    )


def disagreements(prefixes):
    draft_first_difference = [0] * (DEPTH + 1)
    target_disagreement = {
        draft: [dict(compared=0, different=0, reachable_in_both=0,
                     different_when_reachable_in_both=0) for _ in range(DEPTH + 1)]
        for draft in ("fp", "lq")
    }
    target_margin = {draft: {"fp": [], "lq": []} for draft in ("fp", "lq")}
    causal_examples = []
    lost_examples = {}
    for prefix, cells in prefixes:
        draft_match = matching_prefix(cells["fp/fp"].proposed, cells["fp/lq"].proposed)
        draft_first_difference[draft_match] += 1
        for target in ("fp", "lq"):
            left, right = cells[f"{target}/fp"], cells[f"{target}/lq"]
            for p in range(draft_match + 1):
                if left.top1[p] != right.top1[p]:
                    causal_examples.append(dict(prefix=prefix, target=target, position=p + 1,
                                                fp_draft_top1=left.top1[p], lq_draft_top1=right.top1[p]))
            if left.accepted > right.accepted:
                p = right.accepted
                lost_examples.setdefault(f"draft_change_with_{target}_target", dict(
                    prefix=prefix, position=p + 1, accepted_before=left.accepted,
                    accepted_after=right.accepted, fp_proposal=left.proposed[p],
                    lq_proposal=right.proposed[p], fp_draft_top1=left.top1[p],
                    lq_draft_top1=right.top1[p],
                    fp_draft_target_minus_proposed=left.proposal_gaps[p] if left.proposal_gaps else None,
                    lq_draft_target_minus_proposed=right.proposal_gaps[p] if right.proposal_gaps else None))
        for draft in ("fp", "lq"):
            left, right = cells[f"fp/{draft}"], cells[f"lq/{draft}"]
            for p in range(DEPTH + 1):
                diff = left.top1[p] != right.top1[p]
                reachable = min(left.accepted, right.accepted) >= p
                counts = target_disagreement[draft][p]
                counts["compared"] += 1
                counts["different"] += int(diff)
                counts["reachable_in_both"] += int(reachable)
                counts["different_when_reachable_in_both"] += int(reachable and diff)
                if diff and left.margins and right.margins:
                    target_margin[draft]["fp"].append(left.margins[p])
                    target_margin[draft]["lq"].append(right.margins[p])
            if left.accepted > right.accepted:
                p = right.accepted
                lost_examples.setdefault(f"target_change_with_{draft}_draft", dict(
                    prefix=prefix, position=p + 1, accepted_before=left.accepted,
                    accepted_after=right.accepted, proposal=left.proposed[p],
                    fp_target_top1=left.top1[p], lq_target_top1=right.top1[p],
                    fp_target_top1_margin=left.margins[p] if left.margins else None,
                    lq_target_top1_margin=right.margins[p] if right.margins else None,
                    fp_target_minus_proposed=left.proposal_gaps[p] if left.proposal_gaps else None,
                    lq_target_minus_proposed=right.proposal_gaps[p] if right.proposal_gaps else None))
    return dict(
        draft_first_different_position_counts={
            **{str(p + 1): draft_first_difference[p] for p in range(DEPTH)},
            "all_equal": draft_first_difference[DEPTH],
        },
        fixed_draft_target_disagreement=target_disagreement,
        target_margin_at_disagreement={
            draft: {target: dict(count=len(values), median=median(values) if values else None)
                    for target, values in targets.items()}
            for draft, targets in target_margin.items()
        },
        fixed_target_causality_check=dict(
            disagreements=len(causal_examples), examples=causal_examples[:8]),
        first_acceptance_loss_examples=lost_examples,
    )


def summarize(rows, sources, repeated):
    incomplete = {arm: sum(arm not in cells for cells in rows.values()) for arm in ARMS}
    all_by_arm = {arm: cell_summary([cells[arm] for cells in rows.values() if arm in cells])
                  for arm in ARMS}
    paired = []
    invalid = []
    prefix_hashes = defaultdict(set)
    for prefix, cells in sorted(rows.items()):
        prefix_hashes[prefix[:2]].add(prefix[2])
        if len(cells) != len(ARMS):
            continue
        changed = [draft for draft in ("fp", "lq")
                   if cells[f"fp/{draft}"].proposed != cells[f"lq/{draft}"].proposed]
        if changed:
            invalid.append(dict(prefix=prefix, changed_fixed_draft=changed))
            continue
        paired.append((prefix, cells))
    requests = defaultdict(list)
    for item in paired:
        requests[item[0][0]].append(item)
    metrics = disagreements(paired)
    conflicting_prefixes = sum(len(hashes) > 1 for hashes in prefix_hashes.values())
    return dict(
        comparison="target precision / draft source at the same committed prefix",
        unit="tokens per verification round, target bonus/correction contributes one",
        sources=sources, identical_duplicates=repeated,
        distinct_prefixes=len(rows), complete_matched_prefixes=len(paired),
        complete_matched_requests=len(requests),
        absent_cells_by_arm=incomplete, different_prefix_hash_at_same_request_and_length=conflicting_prefixes,
        mismatched_fixed_draft_prefixes=len(invalid), mismatched_fixed_draft_examples=invalid[:8],
        available_arms=all_by_arm,
        paired_arms={arm: cell_summary([cells[arm] for _, cells in paired]) for arm in ARMS},
        mean_paired_effects=mean_effects(paired),
        window_clock=phase_summary(paired),
        request_breakdown={req: dict(prefixes=len(subset), **mean_effects(subset))
                           for req, subset in requests.items()},
        **metrics,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="+", help="Normalized crossed JSONL rows")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--strict", action="store_true", help="Fail on incomplete or incompatible diagnostics")
    args = parser.parse_args()
    rows, sources, repeated = read_cells(args.inputs)
    result = summarize(rows, sources, repeated)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if args.strict and (not result["complete_matched_prefixes"] or
                        any(result["absent_cells_by_arm"].values()) or
                        result["mismatched_fixed_draft_prefixes"] or
                        result["different_prefix_hash_at_same_request_and_length"] or
                        result["fixed_target_causality_check"]["disagreements"]):
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
