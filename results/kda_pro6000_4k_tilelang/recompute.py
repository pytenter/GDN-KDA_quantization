"""Validate the public 4K receipts and recompute same-repeat throughput ratios."""
from argparse import ArgumentParser
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import median


ROOT = Path(__file__).resolve().parent
BATCHES = (32, 128, 256)
METHODS = ("native_fp32", "dense", "direct")
REPEATS = (1, 2, 3)


def read(name):
    return json.loads((ROOT / name).read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def stats(values):
    return dict(median=median(values), low=min(values), high=max(values))


def main():
    parser = ArgumentParser()
    parser.add_argument("--output", type=Path, help="Write the recomputed summary to a new JSON file")
    args = parser.parse_args()
    spec = read("manifest.json")
    book = read("inputs.json")
    assert digest(ROOT / "inputs.json") == spec["dataset"]["frozen_input_sha256"]
    assert digest(ROOT / "model_files.json") == spec["model"]["model_files_sha256"]
    for filename, expected in spec["numerical_file_sha256"].items():
        assert digest(ROOT / "numerics" / filename) == expected, filename
    source = ROOT.parent.parent / "deployment_variants/20261206/kda_pro6000_4k_tilelang/source"
    for filename, expected in spec["gpu_source_sha256"].items():
        assert digest(source / filename) == expected == spec["source_sha256_at_measurement"][filename], filename
    assert len(book["ordered"]) == len(set(book["ordered"])) == max(BATCHES)
    ordered = [(case, book["inputs"][case]["inputs"]["4096"]["sha256"]) for case in book["ordered"]]
    assert all(book["inputs"][case]["inputs"]["4096"]["n"] == 4096 for case, _ in ordered)
    input_digests = {b:sha256(json.dumps(ordered[:b], separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()
                     for b in BATCHES}
    with (ROOT / "timing.csv").open(newline="") as stream:
        timing = list(csv.DictReader(stream))
    receipts = [json.loads(line) for line in (ROOT / "receipts.jsonl").read_text().splitlines()]
    timing_ids = {row["run_id"]:row for row in timing}
    expected_keys = {(b, r, method) for b in BATCHES for r in REPEATS for method in METHODS}
    assert len(timing_ids) == len(timing) == len(receipts) == len(expected_keys)
    archived = {}
    positions = {}
    for receipt in receipts:
        batch, repeat, method = key = (receipt["batch"], receipt["repeat"], receipt["method"])
        run_id = f"b{batch}-r{repeat}-{method}"
        row = timing_ids[run_id]
        assert receipt["run_id"] == run_id and key not in archived
        assert receipt["exit_code"] == 0 and receipt["measured_steps"] == receipt["graph_replays"] == 64
        assert receipt["unique_slots"] == batch and receipt["active_batch_histogram"] == {str(batch):64}
        assert receipt["prompt_tokens"] == 4096 and receipt["input_order_sha256"] == input_digests[batch]
        assert positions.setdefault(batch, receipt["decode_positions_at_start"]) == receipt["decode_positions_at_start"]
        assert receipt["w16_writes_histogram"] == ({} if method == "native_fp32" else {"4":batch})
        mode = "tilelang" if method == "direct" else method
        assert receipt["implementation"] == mode == row["implementation"]
        assert receipt["model_state"] == ("native fp32" if method == "native_fp32" else "rank4 int8 W16")
        assert (int(row["batch"]), int(row["repeat"]), row["method"]) == key
        assert receipt["committed_tokens"] == int(row["committed_tokens"]) == batch * 64
        assert receipt["seconds"] == float(row["seconds"]) and receipt["seconds"] > 0
        rate = receipt["committed_tokens"] / receipt["seconds"]
        assert rate == float(row["tok_s"])
        assert len(receipt["outputs_sha256"]) == batch
        assert all(re.fullmatch(r"[0-9a-f]{64}", h) for h in receipt["outputs_sha256"])
        archived[key] = (rate, receipt)
    assert set(archived) == expected_keys
    paired, table = [], []
    metric_names = ("fp_tok_s", "old_tok_s", "direct_tok_s", "direct_over_fp", "direct_over_old", "old_over_fp")
    for batch in BATCHES:
        group = []
        for repeat in REPEATS:
            (fp, a), (old, b), (new, c) = (archived[batch, repeat, method] for method in METHODS)
            matches = sum(x == y for x, y in zip(b["outputs_sha256"], c["outputs_sha256"]))
            group.append(dict(batch=batch, repeat=repeat, fp_tok_s=fp, old_tok_s=old, direct_tok_s=new,
                              direct_over_fp=new / fp, direct_over_old=new / old, old_over_fp=old / fp,
                              old_direct_same_output=matches, total_requests=batch,
                              receipt_ids=[entry["run_id"] for entry in (a, b, c)]))
        paired.extend(group)
        table.append(dict(batch=batch, pairs=len(group), output_matches=sum(row["old_direct_same_output"] for row in group),
                          requests=sum(row["total_requests"] for row in group),
                          **{metric:stats([row[metric] for row in group]) for metric in metric_names}))
    checked = dict(completed=len(archived), expected=len(expected_keys), paired=len(paired),
                   direct_implementation="tilelang", observations=paired, table=table)
    assert checked == read("summary.json")
    if args.output:
        args.output.write_text(json.dumps(checked, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print("Verified all 27 closed timings, 9 matched triplets, and frozen source and evidence hashes.")
    for row in table:
        print(f"Batch {row['batch']:>3}: {row['direct_tok_s']['median']:.3f} tok/s, "
              f"{row['direct_over_old']['median']:.6f}× old LQ, {row['direct_over_fp']['median']:.6f}× FP32")


if __name__ == "__main__":
    main()
