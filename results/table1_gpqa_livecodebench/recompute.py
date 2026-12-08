"""Recompute aggregate and same-question scores from the public receipt index."""

from argparse import ArgumentParser
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
DEPLOYMENT = HERE.parents[1] / "deployment_variants/20261208/table1_gpqa_livecodebench"
sys.path.insert(0, str(DEPLOYMENT))
from collect import summarize
from protocol import digest, read


def recompute(rows):
    with TemporaryDirectory() as temp:
        directory = Path(temp)
        summarize(directory, rows, ["gdn", "kda"], {})
        summary = read(directory / "summary.json")
    summary.pop("time")
    summary.pop("sites")

    groups = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        if row["correct"] is not None:
            group = groups[row["model"], row["task"]]
            key = row["question_id"], row["seed"], row["input_sha256"], row["prepared_sha256"]
            group[row["configuration"]][key] = row["correct"]

    paired = []
    for (model, task), configurations in sorted(groups.items()):
        for (left, scores_a), (right, scores_b) in combinations(sorted(configurations.items()), 2):
            common = scores_a.keys() & scores_b.keys()
            if common:
                paired.append(dict(model=model, task=task, configuration_a=left, configuration_b=right,
                                   paired=len(common), correct_a=sum(scores_a[k] for k in common),
                                   correct_b=sum(scores_b[k] for k in common),
                                   only_a=sum(scores_a[k] and not scores_b[k] for k in common),
                                   only_b=sum(scores_b[k] and not scores_a[k] for k in common)))
    summary["matched_configurations"] = paired
    return summary


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="check the committed summary against the case file")
    args = parser.parse_args()
    cases = HERE / "cases.jsonl"
    with cases.open() as handle:
        result = recompute([json.loads(line) for line in handle if line.strip()])
    result["cases_sha256"] = digest(cases)
    if args.verify:
        original = read(HERE / "summary.json")
        assert all(original[k] == v for k, v in result.items()), "public snapshot summary disagrees with the cases"
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
