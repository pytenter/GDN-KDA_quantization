"""Recompute AIME26 Table 1 scores within each frozen protocol."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path


def build(folder):
    raw = (folder / "cases.jsonl").read_bytes()
    manifest = json.loads((folder / "manifest.json").read_bytes())
    assert sha256(raw).hexdigest() == manifest["cases_sha256"]
    by_run = defaultdict(lambda: defaultdict(dict))
    for line in raw.splitlines():
        row = json.loads(line)
        run = row["run_id"]
        assert row["protocol_sha256"] == manifest["protocol_sha256"][run]
        cohort = by_run[run][row["configuration"]]
        key = row["question_id"], row["seed"]
        assert key not in cohort and row["seed"] in (1, 2, 3)
        assert row["correct"] is None or type(row["correct"]) is bool
        cohort[key] = row

    def counts(rows):
        scored = [row for row in rows if row["correct"] is not None]
        return dict(scored=len(scored), correct=sum(row["correct"] for row in scored),
                    length=sum(row["stop"] == "length" for row in scored),
                    verified_historical_leapquant_b=sum(
                        row["provenance"] == "verified_historical_leapquant_b" for row in scored
                    ))

    result = {}
    for run, configs in sorted(by_run.items()):
        if "_leapquant_bf_" in run:
            for config in ("B", "F"):
                configs.setdefault(config, {})
        totals = {}
        pairs = []
        for config, rows in sorted(configs.items()):
            by_seed = {
                str(seed): {
                    **counts([r for (_,s),r in rows.items() if s==seed]),"expected":30,
                } for seed in (1,2,3)
            }
            totals[config] = dict(**counts(list(rows.values())), expected=90, by_seed=by_seed,
                                  unscored=dict(Counter(r["status"] for r in rows.values() if r["correct"] is None)))
        for (left,a),(right,b) in combinations(sorted(configs.items()),2):
            common = [(a[k],b[k]) for k in sorted(a.keys() & b.keys())
                      if a[k]["correct"] is not None and b[k]["correct"] is not None]
            if not common:
                continue
            assert all(x["prompt_sha256"] == y["prompt_sha256"] for x,y in common
                       if x["prompt_sha256"] and y["prompt_sha256"])
            pairs.append(dict(a=left,b=right,n=len(common),
                              only_a=sum(x["correct"] and not y["correct"] for x,y in common),
                              only_b=sum(y["correct"] and not x["correct"] for x,y in common)))
        result[run] = dict(configurations=totals, paired=pairs)
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--verify",action="store_true")
    args = parser.parse_args()
    folder = Path(__file__).resolve().parent
    output = build(folder)
    if args.verify:
        assert output == json.loads((folder / "summary.json").read_bytes())
    print(json.dumps(output,indent=2))


if __name__ == "__main__":
    main()
