"""Verify aggregate throughput against the public measurement receipts."""

from collections import defaultdict
import csv
import gzip
import json
from math import isclose
from pathlib import Path
from statistics import median


def read(path):
    return json.loads(path.read_bytes())


def close(actual,reference):
    assert isclose(actual,reference,rel_tol=1e-12,abs_tol=1e-12),(actual,reference)


def totals(groups):
    requested = [case for group in groups for case in group["requests"]]
    n = sum(r["output_tokens"] for r in requested)
    assert len(requested)==len({r["id"] for r in requested})
    decode_tokens = sum(g["decode_tokens"] for g in groups)
    decode_seconds = sum(g["decode_seconds"] for g in groups)
    return dict(n=n,decode_tokens=decode_tokens,decode_seconds=decode_seconds,
                e2e=n/sum(g["wall_seconds"] for g in groups),decode=decode_tokens/decode_seconds)


def main():
    folder = Path(__file__).resolve().parent
    groups = defaultdict(list)
    with gzip.open(folder/"measurements.jsonl.gz","rt") as stream:
        for line in stream:
            item = json.loads(line)
            assert item["actual_batch"]==len(item["requests"])
            assert item["decode_tokens"]==sum(r["output_tokens"]-r["tokens_at_batch_decode_start"]
                                              for r in item["requests"])
            groups[item["run"]].append(item)
    proof = read(folder/"receipt-audit.json")
    assert set(groups)==proof["receipts"].keys()
    assert sum(sum(g["actual_batch"] for g in groups[key]) for key in groups if key.startswith("gsm-"))==4608
    assert sum(sum(g["actual_batch"] for g in groups[key]) for key in groups if key.startswith("speed"))==64
    seen = {}
    for row in read(folder/"gsm8k-repeats.json"):
        batch, repeat, config = row["batch"],row["repeat"],row["config"]
        measured = groups[f"gsm-b{batch}-r{repeat}-{config}"]
        assert all(case["output_tokens"]==256 and case["stop"]=="length"
                   for g in measured for case in g["requests"])
        assert [g["actual_batch"] for g in measured]==row["actual_batches"]
        rates = totals(measured)
        for key in ("e2e","decode"):
            close(rates[key],row[key])
        seen[batch,repeat,config] = rates

    summary = read(folder/"summary.json")
    for row in summary["gsm"]:
        batch, config = row["batch"],row["config"]
        for key in ("e2e","decode"):
            close(median(seen[batch,i,config][key] for i in (1,2,3)),row[key])
            close(median(seen[batch,i,config][key]/seen[batch,i,"B-Snapshot"][key] for i in (1,2,3)),
                  row[key+"_speedup"])

    indexed = {}
    for row in summary["speedbench"]:
        dataset, config = row["dataset"],row["config"]
        group = [g for block in (1,2) for g in groups[f"{dataset}-{config}-block{block}"]]
        close(totals(group)["decode"],row["decode_tps"])
        indexed[dataset,config] = {g["requests"][0]["id"]:g for g in group}
    with (folder/"speedbench-pairs.csv").open() as stream:
        pairs = list(csv.DictReader(stream))
    assert len(pairs)==32
    for pair in pairs:
        b,c = (indexed[pair["dataset"],arm][pair["id"]] for arm in ("B-Replay","C-Replay"))
        assert b["requests"][0]["input_sha256"]==c["requests"][0]["input_sha256"]
        if pair["c_b_decode_ratio"]:
            close((c["decode_tokens"]/c["decode_seconds"])/(b["decode_tokens"]/b["decode_seconds"]),
                  float(pair["c_b_decode_ratio"]))
        close(c["wall_seconds"]/b["wall_seconds"],float(pair["c_b_wall_ratio"]))
    print("Verified 18 GSM8K repetitions, 64 SPEED-Bench requests, and 32 prompt pairs.")


if __name__ == "__main__":
    main()
