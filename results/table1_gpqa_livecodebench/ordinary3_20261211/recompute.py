"""Recompute both cohorts from the public, verified per-case index."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from recompute import recompute


def build():
    raw = (HERE / "cases.jsonl").read_bytes()
    rows = [json.loads(line) for line in raw.splitlines() if line]
    keys = {
        (r["model"], r["task"], r["configuration"], r["case"], r["seed"])
        for r in rows
    }
    assert len(keys) == len(rows)
    assert all(r["seed"] == 1 for r in rows)
    assert all(r["correct"] is None or type(r["correct"]) is bool for r in rows)
    assert all((r["score_sha256"] is None) == (r["correct"] is None) for r in rows)
    aggregate = recompute(rows)
    active = {1, 2, 4}
    for item in aggregate["configurations"]:
        records = [r for r in rows if all(
            r[k] == item[k] for k in ("model", "task", "configuration")
        )]
        item["stop_metadata_present"] = sum(r["stop"] in ("eos", "length") for r in records)
    result = {"cases_sha256": sha256(raw).hexdigest(), "cohorts": {}}
    for name, select in (
        ("ordinary", lambda x: x in active),
        ("discontinued", lambda x: x not in active),
    ):
        groups = [v for v in aggregate["configurations"] if select(v["configuration"])]
        matched = [v for v in aggregate["matched_configurations"]
                   if select(v["configuration_a"]) and select(v["configuration_b"])]
        totals = {
            task: {
                key: sum(v[key] for v in groups if v["task"] == task)
                for key in ("expected", "generated", "scored", "correct", "pending_score")
            }
            for task in ("gpqa", "lcb")
        }
        result["cohorts"][name] = {
            "totals": totals, "configurations": groups, "matched_configurations": matched,
        }
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    summary = build()
    if args.verify:
        assert summary == json.loads((HERE / "summary.json").read_bytes())
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
