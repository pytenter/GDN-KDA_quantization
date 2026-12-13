"""Reduce native request, effective round and separate GPU diagnostic records."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
import json
from math import fsum
from pathlib import Path
from statistics import median


DATASETS = ("speed8", "speed32")


def read(path):
    return json.loads(path.read_text())


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def csv_write(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, keys)
        writer.writeheader()
        writer.writerows(rows)


def fork(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b), 1) if x != y),
                min(len(a), len(b))+1 if len(a) != len(b) else None)


def collect(root):
    trials, probes, misses = [], {}, []
    profile = defaultdict(list)
    for receipt in sorted((root / "ops").glob("*.exit")):
        path = root / "results" / receipt.stem
        manifest_path = path / "manifest.json"
        code = int(receipt.read_text())
        if not manifest_path.exists():
            misses.append(dict(run=receipt.stem, exit=code))
            continue
        manifest = read(manifest_path)
        if code or not (path / "complete.json").exists():
            misses.append(dict(run=receipt.stem, k=manifest["k"], exit=code))
            continue
        complete = read(path / "complete.json")
        assert complete["passed"]
        k = manifest["k"]
        if complete["phase"] == "qual":
            probes[k] = read(path / "qualification.json")
            continue
        reqs = {r["rid"]: r for r in read(path / "requests.json") if r["mode"] in {"timing", "diag"}}
        by_rid = defaultdict(list)
        for row in records(path / "rounds.jsonl"):
            rid, = row["ids"]
            if rid in reqs:
                by_rid[rid].append(row)
        if complete["phase"] == "diag":
            time_rows = {(r["rid"], r["iteration"]): r["gpu_ms"] for r in read(path / "diagnostic.json")}
        for rid, req in reqs.items():
            hist = Counter()
            clock = []
            tokens = raw_tokens = 0
            prev = None
            for row in by_rid[rid]:
                before, after = row["before"][rid], row["after"][rid]
                raw_tokens += after - before
                # The verifier can finish a candidate window that contains an
                # EOS. SGLang streams only through that EOS.
                n = min(after, req["output_tokens"]) - min(before, req["output_tokens"])
                tokens += n
                if row["mode"] == "DECODE" and n:
                    assert row["verify_graph"] and row["graph"]["verify"]["graph_requests"] == 1
                    assert row["graph"]["verify"]["real_requests"] == 1 and prev is not None
                    if k:
                        assert row["verify_positions_per_request"] == row["target_query_rows"] == k+1
                        assert row["graph"]["draft_extend"]["real_requests"] == row["graph"]["draft_extend"]["graph_requests"] == 1
                        if k > 1:
                            assert row["graph"]["draft"]["real_requests"] == row["graph"]["draft"]["graph_requests"] == 1
                        accepted, = row["accepted_drafts"]
                        assert 0 <= accepted <= k
                    else:
                        assert n == 1
                        accepted = 0
                    hist[accepted] += 1
                    clock.append((row["done_ns"] - prev["done_ns"]) / 1e6)
                    if complete["phase"] == "diag":
                        profile[req["dataset"], k].append(time_rows[rid, row["forward_iter"]])
                prev = row
            assert tokens == req["output_tokens"] and (clock or tokens == 1)
            trim = raw_tokens - tokens
            assert 0 <= trim <= k and (not trim or req["finish"]["type"] == "stop")
            assert not k or len(clock) == req["verify_rounds"]
            assert not k or sum(x*n for x,n in hist.items()) == req["accepted"]
            if complete["phase"] == "timing":
                trials.append(dict(
                    **req, k=k, physical_ring=manifest["circular_slots"], run=receipt.stem,
                    wall_ms=fsum(clock), decode_rounds=len(clock), accepted_hist=list(sorted(hist.items())),
                    committed=tokens-1, submitted_per_round=(tokens-1)/len(clock) if clock else None,
                    trimmed_after_eos=trim,
                ))
    return trials, profile, probes, misses


def make_summary(root):
    trials, profile, probes, misses = collect(root)
    trials.sort(key=lambda r:(r["dataset"],r["k"],r["repeat"],r["index"]))
    unique = {(r["dataset"], r["k"], r["repeat"], r["input_id"]) for r in trials}
    assert len(unique) == len(trials)
    timing = defaultdict(list)
    for r in trials:
        timing[r["dataset"], r["k"], r["repeat"]].append(r)
    rounds = []
    accepted = []
    by_request = defaultdict(dict)
    count_per_split = {n:len(read(root / f"inputs/{n}.json")["cases"]) for n in DATASETS}
    valid_repeats = {key:rs for key, rs in timing.items() if len(rs) == count_per_split[key[0]]}
    for (dataset, k, repeat), rows in sorted(valid_repeats.items()):
        assert len({r["input_id"] for r in rows}) == len(rows)
        rounds.append(dict(
            dataset=dataset, k=k, repeat=repeat, requests=len(rows),
            tok_s=fsum(r["decode_tokens"] for r in rows)/fsum(r["decode_seconds"] for r in rows),
        ))
        if repeat >= 3:
            continue
        for row in rows:
            by_request[dataset,k][row["input_id"],repeat] = row
    results = []
    pref_winners = []
    primary = {}
    for (d,k), by_id in sorted(by_request.items()):
        n = count_per_split[d]
        if len(by_id) != n * 3:
            continue
        rows = list(by_id.values())
        count = sum(r["decode_rounds"] for r in rows)
        hist = Counter()
        for r in rows:
            for pos,m in r["accepted_hist"]:
                hist[pos] += m
        actual = sum(r["decode_tokens"] for r in rows) / fsum(r["decode_seconds"] for r in rows)
        sums = dict(
            dataset=d, k=k, actual_verify_width=k+1 if k else 0, physical_ring=rows[0]["physical_ring"],
            requests=len(rows), tok_s=actual, wall_ms_per_round=fsum(r["wall_ms"] for r in rows)/count,
            submit_per_round=sum(r["committed"] for r in rows)/count,
            accept_per_round=sum(r["accepted"] for r in rows)/count if k else None,
            output_mean=sum(r["output_tokens"] for r in rows)/len(rows),
            output_min=min(r["output_tokens"] for r in rows), output_max=max(r["output_tokens"] for r in rows),
            finish=dict(Counter(r["finish"]["type"] for r in rows)),
        )
        if (d,k) in profile:
            samples = profile[d,k]
            sums["gpu_ms"] = {key:fsum(r[key] for r in samples)/len(samples) for key in samples[0]}
            sums["gpu_profile_rounds"] = len(samples)
        results.append(sums)
        primary[d,k] = sums
        if k:
            prev = count
            for j in range(1, k+1):
                hits = sum(n for a,n in hist.items() if a >= j)
                accepted.append(dict(dataset=d,k=k,j=j,hits=hits,eligible_rounds=count,through_prior=prev,
                                     unconditional=hits/count,conditional=hits/prev if prev else None))
                prev = hits
    paired = []
    for row in results:
        baseline = primary.get((row["dataset"],3))
        if baseline is not None:
            row["delta_vs_3_pct"] = 100*(row["tok_s"]/baseline["tok_s"]-1)
    for d in DATASETS:
        eligible = sorted(k for dataset,k in primary if dataset==d)
        if not eligible:
            continue
        items = {k:by_request[d,k] for k in eligible}
        first = next(iter(items.values()))
        assert all(x.keys()==first.keys() for x in items.values())
        for (i,repeat), r in sorted(first.items()):
            base = items[0][i,repeat] if 0 in items else None
            b3 = items[3][i,repeat] if 3 in items else None
            scores = {}
            for k in eligible:
                x = items[k][i,repeat]
                assert x["input_sha256"] == r["input_sha256"]
                speed = x["decode_tokens"]/x["decode_seconds"]
                scores[k] = speed
                paired.append(dict(dataset=d,input_id=i,repeat=repeat,k=k,tok_s=speed,
                                   output_tokens=x["output_tokens"], stop=x["finish"]["type"],
                                   fork_vs_native=fork(base["output_ids"],x["output_ids"]) if base else None,
                                   fork_vs_k3=fork(b3["output_ids"],x["output_ids"]) if b3 else None))
        for i in sorted({key[0] for key in first}):
            if any(not items[k][i,j]["decode_tokens"] for k in eligible for j in range(3)):
                continue
            values = {k:median(items[k][i,j]["decode_tokens"]/items[k][i,j]["decode_seconds"]
                               for j in range(3)) for k in eligible}
            order = sorted(values, key=values.get, reverse=True)
            pref_winners.append(dict(dataset=d,input_id=i,best=order[0],median_tok_s=values,
                                     runner_up=order[1] if len(order)>1 else None,
                                     best_over_second=(values[order[0]]/values[order[1]] if len(order)>1 else None)))
    decisions = {}
    for d in DATASETS:
        by_rep = {(r["repeat"],r["k"]):r["tok_s"] for r in rounds if r["dataset"]==d}
        ids = sorted(i for i,k in by_rep if k==6 and (i,4) in by_rep)
        pairs = [by_rep[i,6]/by_rep[i,4] for i in ids]
        if not pairs:
            decisions[d] = dict(action="missing", ratios=pairs)
            continue
        mid = median(pairs)
        close = abs(mid-1) <= max(abs(x-mid) for x in pairs)
        action = "repeat" if close and len(pairs)==3 else ("expand" if mid>1 and not close else "keep")
        decisions[d] = dict(action=action, ratios=pairs, median=mid, close=close)
    root_out = root/"analysis"
    root_out.mkdir(exist_ok=True)
    write(root_out/"summary.json",dict(results=results,decisions=decisions,missing=misses,probes=probes))
    write(root_out/"winners.json",pref_winners)
    csv_write(root_out/"repeats.csv",rounds)
    csv_write(root_out/"positions.csv",accepted)
    csv_write(root_out/"paired.csv",paired)
    csv_write(root_out/"requests.csv",[{k:v for k,v in r.items() if k!="output_ids"} for r in trials])
    return decisions


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    print(json.dumps(make_summary(args.root)))
