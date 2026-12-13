"""Serial execution and the declared conditional depth expansion."""

from argparse import ArgumentParser
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess

from summarize import DATASETS, make_summary, read
from report_depth import report


MAIN = (3, 4, 6, 0, 1, 2)


def main(root, stage):
    def record(**extra):
        row = dict(utc=datetime.now(timezone.utc).isoformat(), **extra)
        with (root/"ops/driver.jsonl").open("a") as stream:
            stream.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)

    def run(name, k, phase, *extras):
        stamp = root/f"ops/{name}.exit"
        if stamp.exists():
            return int(stamp.read_text()) == 0
        record(worker=name, k=k, phase=phase, status="starting")
        ret = subprocess.run(["bash", "source/run.sh", name, "--depth", str(k), "--phase", phase, *extras],
                             cwd=root, check=False)
        record(worker=name, k=k, phase=phase, status="exit", code=ret.returncode)
        return ret.returncode == 0

    def qual(k):
        return run(f"qual-k{k}", k, "qual")

    if stage == "qual":
        for k in (0, 3, 6, 1, 2, 4):
            qual(k)
        return
    initial = [k for k in MAIN if (root/f"ops/qual-k{k}.exit").is_file()
               and (root/f"ops/qual-k{k}.exit").read_text().strip()=="0"]
    record(status="initial_timing", depths=initial)
    for k in initial:
        run(f"timing-k{k}", k, "timing")
        make_summary(root)

    decisions = make_summary(root)
    for d in DATASETS:
        if decisions[d]["action"] == "repeat":
            for k in (6, 4):
                run(f"timing-k{k}-extra-{d}", k, "timing", "--datasets", d, "--start", "3", "--repeats", "2")
    decisions = make_summary(root)
    record(status="expansion_decision", decisions=decisions)
    expand = [d for d, row in decisions.items() if row["action"]=="expand"]
    if expand:
        for k in (5, 7, 8):
            if qual(k):
                run(f"timing-k{k}-expanded", k, "timing", "--datasets", *expand)
                make_summary(root)

    summary = read(root/"analysis/summary.json")
    cohorts = {d:[row for row in summary["results"] if row["dataset"]==d] for d in DATASETS}
    groups = {}
    for d, rows in cohorts.items():
        if not rows:
            continue
        winner = max(rows, key=lambda row:row["tok_s"])["k"]
        for k in sorted({3, 4, 6, winner} & {row["k"] for row in rows}):
            groups.setdefault(k, []).append(d)
    for k,d in groups.items():
        run(f"diag-k{k}", k, "diag", "--datasets", *d, "--repeats", "1", "--limit", "4")
        make_summary(root)
    if (root/"analysis/positions.csv").exists():
        report(root)
    record(status="complete")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("stage", choices=("qual","timing"))
    a = p.parse_args()
    main(a.directory, a.stage)
