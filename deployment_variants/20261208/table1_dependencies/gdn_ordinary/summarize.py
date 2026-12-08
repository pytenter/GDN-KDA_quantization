"""Publish paired scores without moving generation trajectories."""
from argparse import ArgumentParser
from collections import Counter
import csv
import fcntl
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from table1_common import (DEVICES, MODES, PROTOCOL, QUESTIONS, ROOT, SEEDS, digest, frozen_inputs, read, save,
                    unit_path, utc, verify_unit)


def data(verify):
    plan = read(ROOT / "plan.json")
    prior = read(ROOT / "history.json")
    assert plan["protocol_sha256"] == PROTOCOL and digest(ROOT / "history.json") == plan["history_sha256"]
    results = {(r["mode"], r["question"], r["seed"]): dict(r, provenance="historical") for r in prior}
    assert len(results) == len(prior) == plan["reuse"]
    cases = frozen_inputs()["cases"]
    for i, gpu in enumerate(DEVICES):
        slot = plan["slots"][str(i)]
        assert slot["gpu"] == gpu
        for mode, units in slot["jobs"].items():
            for question, seed in units:
                key = (mode, question, seed)
                assert key not in results
                route = unit_path(*key)
                status = "missing"
                if (route / "score.json").is_file():
                    status = "scored"
                elif (route / "result.json").is_file():
                    status = "awaiting_score"
                elif (route / "start.json").is_file():
                    status = "incomplete_generation"
                record = dict(mode=mode, question=question, seed=seed, provenance="new", state=status, gpu=gpu,
                              source=str(route))
                if status == "scored":
                    if verify:
                        row = verify_unit(route, cases[question], mode, seed)
                        assert row["gpu"] == gpu
                    else:
                        score = read(route / "score.json")
                        assert score["method"] == mode and (score["question_id"], score["seed"]) == (question, seed)
                        row = dict(correct=score["correct"], finish=score["finish"], output_tokens=score["tokens"])
                    record.update(row)
                results[key] = record
    assert set(results) == {(m, q, s) for m in MODES for q in QUESTIONS for s in SEEDS}
    return plan, results


def pair(results, left, right):
    rows = []
    for q in QUESTIONS:
        for s in SEEDS:
            a, b = (results[m, q, s] for m in (left, right))
            if "correct" in a and "correct" in b:
                rows.append(dict(candidate=left, reference=right, question=q, seed=s,
                                 candidate_correct=a["correct"], reference_correct=b["correct"],
                                 candidate_provenance=a["provenance"], reference_provenance=b["provenance"]))
    wins = sum(r["candidate_correct"] and not r["reference_correct"] for r in rows)
    losses = sum(r["reference_correct"] and not r["candidate_correct"] for r in rows)
    return rows, dict(candidate=left, reference=right, paired=len(rows), rescued=wins, regressed=losses, net=wins-losses)


def stats(plan, results, full_verified):
    counts = {}
    for mode in MODES:
        by_seed = {}
        for seed in SEEDS:
            rows = [results[mode, q, seed] for q in QUESTIONS]
            scored = [row for row in rows if "correct" in row]
            by_seed[str(seed)] = dict(correct=sum(row["correct"] for row in scored), scored=len(scored), expected=len(rows),
                length=sum(row["finish"] == "length" for row in scored),
                new=sum(row["provenance"] == "new" for row in scored))
        counts[mode] = dict(by_seed=by_seed, correct=sum(row["correct"] for row in by_seed.values()),
                            scored=sum(row["scored"] for row in by_seed.values()),
                            length=sum(row["length"] for row in by_seed.values()),
                            new=sum(row["new"] for row in by_seed.values()), expected=90)
    slots = {}
    for slot in ("0", "1"):
        cur = ROOT / "slots" / slot / "current.json"
        if not cur.is_file():
            slots[slot] = dict(phase="not_started")
            continue
        state = read(cur)
        if "evidence" in state:
            path = Path(state["evidence"]) / "current.json"
            if path.is_file():
                case = read(path)
                location = unit_path(case["mode"], case["question"], case["seed"]) / "progress.json"
                state.update(unit=case, progress=read(location) if location.is_file() else {})
        slots[slot] = state
    gaps = Counter(row["state"] for row in results.values() if "correct" not in row)
    return dict(utc=utc(), expected=plan["expected"], reused=plan["reuse"], new_expected=plan["pending"],
                scored=sum(m["scored"] for m in counts.values()), new_scored=sum(m["new"] for m in counts.values()),
                gaps=gaps, result_payloads_freshly_verified=full_verified, counts=counts, slots=slots)


def finalize(summary, results):
    report = ROOT / "report"
    report.mkdir(exist_ok=True)
    pairs, paired = [], []
    for mode in MODES:
        for baseline in ("FP", "LeapQuant", "NativeB"):
            if mode == baseline or (baseline == "NativeB" and mode != "NativeF2048"):
                continue
            archive, aggregate = pair(results, mode, baseline)
            pairs.extend(archive)
            paired.append(aggregate)
    summary["paired"] = paired
    rows = [dict(row, state="scored" if "correct" in row else row["state"]) for row in results.values()]
    fields = sorted({field for row in rows for field in row})
    with NamedTemporaryFile("w", dir=report, delete=False, newline="") as staged:
        writer = csv.DictWriter(staged, fieldnames=fields)
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: (r["mode"], r["question"], r["seed"])))
        cases = Path(staged.name)
    cases.replace(report / "cases.csv")
    with NamedTemporaryFile("w", dir=report, delete=False) as staged:
        for row in pairs:
            staged.write(json.dumps(row, sort_keys=True) + "\n")
        per_pair = Path(staged.name)
    per_pair.replace(report / "paired.jsonl")
    summary["file_sha256"] = {name: digest(report / name) for name in ("cases.csv", "paired.jsonl")}
    save(report / "summary.json", summary)


def main():
    cli = ArgumentParser()
    cli.add_argument("--write", action="store_true")
    cli.add_argument("--when-closed", action="store_true")
    args = cli.parse_args()
    if args.when_closed:
        closed = []
        for slot in ("0", "1"):
            path = ROOT / "slots" / slot / "current.json"
            closed.append(path.is_file() and read(path)["phase"] in ("closed", "incomplete"))
        if not all(closed):
            return
    with (ROOT / "summary.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        plan, rows = data(args.write)
        summary = stats(plan, rows, args.write)
        if args.write:
            finalize(summary, rows)
        print(json.dumps(summary, ensure_ascii=False, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
