"""Verify the published 4K receipts and compute matched throughput ratios."""

import csv
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from statistics import median


ROOT = Path(__file__).resolve().parent
BATCHES = (32, 128, 256)
REPEATS = (1, 2, 3)
ARMS = ("fp", "lq")


def csv_rows(name):
    with (ROOT / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def run_key(row):
    return int(row["batch"]), int(row["repeat"]), row["precision"]


def main():
    timing = csv_rows("4k-timing.csv")
    receipts = [json.loads(line) for line in (ROOT / "receipts.jsonl").read_text().splitlines()]
    receipts_by_key = {run_key(row): row for row in receipts}
    expected = {(batch, repeat, arm) for batch in BATCHES for repeat in REPEATS for arm in ARMS}
    assert len(receipts) == len(receipts_by_key) == len(timing) == len(expected)
    assert receipts_by_key.keys() == expected

    data = json.loads((ROOT / "inputs.json").read_bytes())
    assert len(data["ordered"]) == len(set(data["ordered"])) == 256
    ordered = [(case, data["inputs"][case]["token_sha256_uint32le"]) for case in data["ordered"]]
    input_hashes = {
        size: sha256(json.dumps(ordered[:size], separators=(",", ":")).encode()).hexdigest()
        for size in BATCHES
    }
    rates = {}
    for row in timing:
        batch, repeat, precision = key = run_key(row)
        assert key not in rates
        receipt = receipts_by_key[key]
        assert receipt["archived_receipt"] == row["receipt"]
        assert receipt["exit_code"] == receipt["preemptions"] == 0
        assert receipt["measured_steps"] == receipt["cuda_graph_replays"] == 64
        assert receipt["request_count"] == batch
        assert receipt["active_rows"] == [dict(requests=batch, scheduled_tokens=batch, steps=64)]
        assert receipt["input_list_sha256"] == input_hashes[batch]
        assert int(row["committed"]) == batch * 64 and float(row["seconds"]) > 0
        rate = int(row["committed"]) / float(row["seconds"])
        assert isclose(rate, float(row["tok_s"]), rel_tol=1e-12)
        rates[batch, repeat, precision] = rate
    assert rates.keys() == expected

    summary = csv_rows("4k-summary.csv")
    assert tuple(int(row["batch"]) for row in summary) == BATCHES
    print("Batch  FP32 tok/s  LeapQuant tok/s  LQ/FP median  LQ/FP range")
    for row in summary:
        batch = int(row["batch"])
        fp, lq = ([rates[batch, repeat, arm] for repeat in REPEATS] for arm in ARMS)
        ratios = [candidate / control for control, candidate in zip(fp, lq)]
        assert [int(row[name]) for name in ("fp_n", "lq_n", "paired")] == [3, 3, 3]
        computed = {"fp_tok_s": median(fp), "lq_tok_s": median(lq), "speedup": median(ratios)}
        for name, number in computed.items():
            assert isclose(number, float(row[name]), rel_tol=1e-12)
        print(f"{batch:>5}  {median(fp):>10.3f}  {median(lq):>15.3f}  "
              f"{median(ratios):>12.3f}  {min(ratios):.3f}–{max(ratios):.3f}")


if __name__ == "__main__":
    main()
