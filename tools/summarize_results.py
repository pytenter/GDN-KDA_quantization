"""Recompute accuracy, paired rescue/regression counts and measured decode rates."""
import argparse
import csv
import itertools
import json
import math
from collections import defaultdict
from pathlib import Path


def jsonl(path):
    with path.open() as file:
        return [json.loads(line) for line in file if line.strip()]


def cases(root, catalog):
    rows = defaultdict(list)
    indexed = set()
    for name in sorted({run["case_file"] for run in catalog if run.get("case_file")}):
        with (root / name).open(newline="") as file:
            for r in csv.DictReader(file):
                key = (r["run_id"], r["question"], int(r["seed"]))
                if key in indexed:
                    raise ValueError(f"Duplicate canonical unit {key}")
                indexed.add(key)
                if r["state"] == "scored" and r["correct"] not in ("0", "1"):
                    raise ValueError(f"Missing scored outcome at {key}")
                if r["state"] != "scored" and r["correct"]:
                    raise ValueError(f"Score assigned to an unscored unit {key}")
                rows[r["run_id"]].append(r)
    return rows


def accuracy(rows):
    judged = [r for r in rows if r["state"] == "scored"]
    correct = sum(r["correct"] == "1" for r in judged)
    return {
        "observed": len(rows),
        "scored": len(judged),
        "correct": correct,
        "accuracy_percent": round(100 * correct / len(judged), 6) if judged else None,
        "scored_length_cap": sum(r["truncated"] == "1" for r in judged),
        "pending_score": sum(r["state"] == "pending_score" for r in rows),
        "failed": sum(r["state"] == "failed" for r in rows),
        "unverified": sum(r["state"] == "unverified" for r in rows),
    }


def matches(left, right):
    # Within a reviewed protocol family, independently require matching input,
    # cap and scorer/gold identities on every paired unit.
    fields = ("prompt_sha256", "prompt_tokens", "output_cap", "scorer_sha256", "gold_sha256")
    return all(left[k] and left[k] == right[k] for k in fields)


def pair(left, right, seed=None):
    def index(rows):
        return {(r["question"], r["seed"]): r for r in rows
                if r["state"] == "scored" and (seed is None or r["seed"] == seed)}
    a, b = index(left), index(right)
    keys = a.keys() & b.keys()
    valid = sorted(key for key in keys if matches(a[key], b[key]))
    outcomes = [(a[k]["correct"] == "1", b[k]["correct"] == "1") for k in valid]
    return {
        "n": len(valid),
        "common_before_identity_check": len(keys),
        "unmatched_identity": len(keys) - len(valid),
        "distinct_questions": len({q for q, _ in valid}),
        "left_correct": sum(x for x, _ in outcomes),
        "right_correct": sum(y for _, y in outcomes),
        "both_correct": sum(x and y for x, y in outcomes),
        "both_wrong": sum(not x and not y for x, y in outcomes),
        "right_only": sum(y and not x for x, y in outcomes),
        "left_only": sum(x and not y for x, y in outcomes),
    }


def throughput(root):
    measured = jsonl(root / "long_decode" / "windows.jsonl")
    output = []
    for row in measured:
        start = row["start"]
        end = row["end"]
        seconds = end["seconds"] - start["seconds"]
        count = end["tokens"] - start["tokens"]
        eos = row["first_eos"]
        if seconds <= 0 or count <= 0:
            raise ValueError(f"Invalid decode window {row['run_id']}")
        if count != row["committed_tokens"] or not math.isclose(seconds, row["seconds"]):
            raise ValueError(f"Window endpoints disagree with recorded timing {row['run_id']}")
        rate = count / seconds
        if not math.isclose(rate, row["recorded_tok_s"], rel_tol=1e-10):
            raise ValueError(f"Recorded rate disagrees with endpoints {row['run_id']}")
        if row["contains_post_eos"] != (eos is not None and eos < end["tokens"]):
            raise ValueError(f"EOS marker disagrees with endpoints {row['run_id']}")
        output.append(dict(run_id=row["run_id"], horizon=row["horizon"], tok_s=round(rate, 6),
                           contains_post_eos=row["contains_post_eos"]))
    by_id = {(item["run_id"], item["horizon"]): item["tok_s"] for item in output}
    comparisons = [
        dict(model=model, horizon=h, rift_vs_full_percent=round(100 * (
            by_id[f"speed-{model}-rift", h] / by_id[f"speed-{model}-full", h] - 1), 4))
        for model in ("gdn", "kda") for h in sorted({x["horizon"] for x in output})
    ]
    return {"windows": output, "comparisons": comparisons}


def ruler_summary(root):
    rows = jsonl(root / "ruler_128k" / "cases.jsonl")
    arms = {}
    for arm in "CD":
        values = [r["arms"][arm] for r in rows]
        def average(field):
            return sum(y[field] for y in values) / len(values)
        arms[arm] = {
            "recall_percent": 25 * average("correct_values"),
            "all_four": sum(y["correct_values"] == 4 for y in values),
            "mean_tokens_per_round": sum((y["output_tokens"] - 1) / y["rounds"] for y in values) / len(values),
            "accepted_draft_fraction": sum(y["accepted_drafts"] for y in values) / sum(y["proposed_drafts"] for y in values),
            "decode_tok_s": sum(y["output_tokens"] - y["first_chunk_tokens"] for y in values) / sum(y["decode_seconds"] for y in values),
            "ttft_seconds": average("ttft_seconds"),
            "total_seconds": average("total_seconds"),
        }
    remote = [e for row in rows for e in row["evidence"] if e["far"]]
    return dict(pairs=len(rows), arms=arms,
                identical=sum(row["result_tokens_identical"] for row in rows),
                initial_selection_only=sum(row["d_refresh_count"] == 1 for row in rows),
                far_evidence=dict(total=len(remote), completely_visible=sum(e["d_full"] for e in remote),
                                  overlapping=sum(e["d_overlap"] for e in remote)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path(__file__).resolve().parents[1] / "results")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.results
    catalog = jsonl(root / "runs.jsonl")
    rows = cases(root, catalog)
    totals = {}
    groups = defaultdict(list)
    for run in catalog:
        run_id = run["run_id"]
        if run.get("case_file"):
            trials = rows[run_id]
            per_seed = {str(seed): accuracy([r for r in trials if int(r["seed"]) == seed])
                        for seed in run["seeds"]}
            totals[run_id] = {"all": accuracy(trials), "seeds": per_seed,
                              "planned": run["planned_cases"]}
            if run.get("comparison_family"):
                groups[run["comparison_family"]].append(run_id)
            for family in run.get("additional_comparison_families", []):
                groups[family].append(run_id)
    comparisons = []
    common = []
    for family, ids in groups.items():
        for left, right in itertools.combinations(ids, 2):
            result = pair(rows[left], rows[right])
            comparisons.append(dict(comparison_family=family, left=left, right=right, **result,
                                    by_seed={str(s): pair(rows[left], rows[right], str(s)) for s in (1, 2)}))
        if len(ids) < 2:
            continue
        indexed = [{(r["question"], r["seed"]): r for r in rows[i] if r["state"] == "scored"} for i in ids]
        overlap = set.intersection(*(set(x) for x in indexed))
        valid = sorted(k for k in overlap if all(matches(indexed[0][k], g[k]) for g in indexed))
        common.append(dict(comparison_family=family, n=len(valid), distinct_questions=len({k[0] for k in valid}),
                           correct={arm: sum(view[k]["correct"] == "1" for k in valid)
                                    for arm, view in zip(ids, indexed)},
                           by_seed={str(s): {"n": sum(int(k[1]) == s for k in valid),
                                             "correct": {arm: sum(int(k[1]) == s and view[k]["correct"] == "1" for k in valid)
                                                         for arm, view in zip(ids, indexed)}}
                                    for s in (1, 2)}))
    result = dict(accuracy=totals, pairs=comparisons, common_samples=common, throughput=throughput(root),
                  ruler=ruler_summary(root))
    text = json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(text)
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
