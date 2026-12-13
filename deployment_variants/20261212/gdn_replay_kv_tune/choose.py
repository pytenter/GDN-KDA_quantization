"""Freeze a two-length attention selection and a predeclared tie-break rule."""

from argparse import ArgumentParser
import csv
import json
from math import sqrt
from pathlib import Path
from statistics import median


LONG = (40960, 81920)
TIE_MARGIN = 0.03


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--after-short", action="store_true")
    args = parser.parse_args()
    root = args.root
    selection = root / "results/selection"
    source = json.loads((selection / "selection.json").read_text())
    valid = {name: by for name, by in source["stats"].items() if len(by) == 3}
    assert "grouped-16" in valid and "extend" in valid
    minima = {p: min(by[str(p)]["ms"] for by in valid.values()) for p in LONG}
    score = {name: sqrt((by[str(LONG[0])]["ms"] / minima[LONG[0]]) * (by[str(LONG[1])]["ms"] / minima[LONG[1]]))
             for name, by in valid.items()}
    ordered = sorted(score, key=score.get)
    primary, alternative = ordered[:2]
    per_point = {p: min(valid.keys(), key=lambda name: valid[name][str(p)]["ms"])
                 for p in (10240, *LONG)}
    needs = score[alternative] / score[primary] - 1 <= TIE_MARGIN
    chosen = primary
    rationale = "minimum geometric mean of median per-layer latency normalized by each long point's minimum"
    if args.after_short:
        short = json.loads((root / "short-comparison.json").read_text())
        ratios = []
        for p in LONG:
            data = short[str(p)]
            if data["same_prefix_candidate_rounds"] >= 5:
                assert data["path_a"] == primary and data["path_b"] == alternative
                ratios.append(data["b_over_a_wall_median"])
        if len(ratios) == 2:
            ratio = sqrt(ratios[0] * ratios[1])
            chosen = alternative if ratio < 1 else primary
            rationale = "geometric mean of same-prefix same-candidate full-round paired wall ratios at both long points"
        else:
            rationale += "; short runs retained but had insufficient same-prefix candidate pairs at both lengths"
    with (selection / "timing.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    pairs = {}
    for p in (10240, *LONG):
        times = {(int(r["repeat"]), r["route"]): float(r["ms"]) for r in rows if int(r["point"]) == p}
        pairs[p] = {}
        for ref in ("extend", "upstream-default", "upstream-16", "grouped-16"):
            factors = [times[(i, ref)] / val for (i, name), val in times.items()
                       if name == chosen and (i, ref) in times]
            if factors:
                pairs[p][ref] = dict(speedup_median=median(factors), minimum=min(factors), maximum=max(factors))
    decision = dict(winner=chosen, kernel_primary=primary, kernel_runner_up=alternative,
                    normalized_long_latency=score, point_winners=per_point,
                    short_required=needs, short_used=args.after_short, tie_margin=TIE_MARGIN,
                    paired_speedup_over_reference=pairs, rationale=rationale)
    (root / "decision.json").write_text(json.dumps(decision, indent=2) + "\n")
    print(json.dumps(decision, indent=2), flush=True)


if __name__ == "__main__":
    main()
