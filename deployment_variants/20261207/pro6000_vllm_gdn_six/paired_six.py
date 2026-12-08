"""Complete the six target-split GDN cases and check a larger real batch."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
import time

from six_case import HERE, digest, long_case, measure, split_case
import paired_refresh
import paired_target_split
from paired_stage0 import GPU_UUID, STEPS, read, save

LENGTH = long_case.LENGTH
BATCH = 32
PROBE_BATCH = 44
MODES = ("fp-A", "fp-B", "fp-F", "lq-A", "lq-B", "lq-F")
REUSE = {"lq-B": "split_b", "lq-F": "split_f"}
ORDERS = (
    ("fp-A", "lq-A", "fp-B", "fp-F"),
    ("fp-F", "fp-B", "lq-A", "fp-A"),
    ("fp-B", "fp-A", "fp-F", "lq-A"),
)
COMPARISONS = (
    ("fp-B", "fp-A"), ("fp-F", "fp-A"), ("fp-F", "fp-B"),
    ("lq-B", "lq-A"), ("lq-F", "lq-A"), ("lq-F", "lq-B"),
    ("lq-A", "fp-A"), ("lq-B", "fp-B"), ("lq-F", "fp-F"), ("lq-F", "fp-A"),
)
SHARED = (
    "model", "context", "batch", "repeat", "steps", "warm_min", "max_new_tokens",
    "uuid", "vllm", "tilelang", "torch", "cuda", "author_commit", "author_source_sha256",
    "model_files", "model_runner", "prefill_policy", "frozen_book_sha256",
)


def point(root, mode, batch, repeat):
    phase = "smoke" if repeat == 0 else "formal" if batch == BATCH else "capacity"
    return root / phase / f"{mode}-b{batch}-r{repeat}"


def draft_path(manifest, timing, strategy, batch):
    if strategy == "A":
        assert timing["committed"] == STEPS * batch
        assert manifest["config"].get("speculative_config") is None
        return
    assert manifest["config"]["speculative_config"] == dict(method="mtp", num_speculative_tokens=3)
    if strategy != "F":
        return
    before, after = (timing[f"selection_{edge}"] for edge in ("before", "after"))
    assert after["budget"] == before["budget"] == 2048
    assert after["initial"] == before["initial"] == batch
    assert after["dense_decode_reads"] == before["dense_decode_reads"]
    assert after["refreshes"] > before["refreshes"]
    for name in ("indexed_forwards", "replays"):
        first, last = (row["draft_graph"][name] for row in (before, after))
        assert [y-x for x, y in zip(first, last)] == [STEPS] * 3
    assert after["last_refresh"]["source"] == "target"


def checked(path, receipt, mode, batch, repeat, reused):
    manifest, timing = receipt
    precision, strategy = mode.split("-")
    width = 1 if strategy == "A" else 4
    assert (manifest["precision"], manifest["strategy"], manifest["batch"], manifest["repeat"]) == (
            precision, strategy, batch, repeat)
    assert manifest["uuid"].removeprefix("GPU-") == GPU_UUID and manifest["context"] == LENGTH
    assert (manifest["warm_min"], manifest["max_new_tokens"], manifest["steps"], manifest["width"]) == (16, 768, STEPS, width)
    assert manifest["diagnostic"] is False
    config = manifest["config"]
    assert config["compilation_config"] == dict(cudagraph_mode="FULL_DECODE_ONLY",
                                                 cudagraph_capture_sizes=[batch * width])
    assert config["dtype"] == "bfloat16" and config["mamba_ssm_cache_dtype"] == "float32"
    assert config["tensor_parallel_size"] == 1
    _, expected_inputs, book = long_case.load_inputs(Path(config["model"]).parent.parent, "gdn", LENGTH, batch)
    assert list(manifest["inputs"].items()) == list(expected_inputs.items())
    assert book == manifest["frozen_book_sha256"]
    assert timing["active_rows"] == [[batch, batch*width, STEPS]] and timing["preemptions"] == 0
    assert timing["graph_replays_per_round"] == [4 if strategy == "F" else 1] * STEPS
    assert sum(timing["per_round"]) == sum(v["count"] for v in timing["outputs"].values()) == timing["committed"]
    assert timing["tok_s"] == timing["committed"] / timing["seconds"]
    assert paired_refresh.no_timed_compilation(path)
    assert read(path / "exit.json")["returncode"] == 0
    if not reused:
        binding = manifest["six_group"]
        assert binding["source_sha256"] == digest(HERE / "six_case.py")
        assert binding["inputs_source_sha256"] == long_case.source_hash()
        assert binding["state_dtype"] == ("float32" if precision == "fp" else "rank4_int8_w16")
        if repeat == 0:
            assert len(read(path / "precision_probe.json")["layers"]) == 24
    if strategy != "A":
        binding = manifest["target_verifier_benchmark"]
        assert binding["backend"] == "split" and binding["full_target_history"] and binding["split_count"] == 16
        assert binding["source_sha256"] == split_case.source_hashes()
        paired_target_split.validate_target_receipt(path, batch)
    if strategy == "F":
        assert manifest["refresh_benchmark"]["source_sha256"] == paired_refresh.source_hashes()
        assert read(path / "refresh_kernel.json")["timed_refreshes"] > 0
    draft_path(manifest, timing, strategy, batch)
    return path, manifest, timing


def latest(root, prior, mode, batch, repeat):
    if mode in REUSE and batch == BATCH:
        result = paired_target_split.latest(prior, REUSE[mode], batch, repeat)
        assert result is not None, (mode, repeat)
        return checked(result[0], result[1:], mode, batch, repeat, True)
    for path in sorted(point(root, mode, batch, repeat).glob("*/"), reverse=True):
        if not (path / "exit.json").is_file() or read(path / "exit.json")["returncode"] != 0:
            continue
        if not paired_refresh.no_timed_compilation(path):
            continue
        receipt = (read(path/"manifest.json"), read(path/"timing.json"))
        if receipt[0]["six_group"]["source_sha256"] != digest(HERE / "six_case.py"):
            continue
        return checked(path, receipt, mode, batch, repeat, False)
    return None


def execute(root, prior, mode, batch, repeat):
    if (ready := latest(root, prior, mode, batch, repeat)) is not None:
        print("REUSE", mode, ready[0], flush=True)
        return ready
    path = point(root, mode, batch, repeat) / str(time.time_ns())
    path.parent.mkdir(parents=True, exist_ok=True)
    precision, strategy = mode.split("-")
    argv = [sys.executable, "-B", "-u", str(HERE/"six_case.py"), "--precision", precision,
            "--strategy", strategy, "--out", str(path), "--batch", str(batch), "--repeat", str(repeat)]
    if repeat == 0:
        argv.append("--check")
    print("START", mode, path, flush=True)
    with path.with_suffix(".log").open("x") as log:
        result = subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT, check=False)
    save(path/"exit.json", dict(returncode=result.returncode, argv=argv))
    result.check_returncode()
    record = latest(root, prior, mode, batch, repeat)
    if record is None or record[0] != path:
        raise RuntimeError(f"Invalid {mode} receipt at {path}")
    print("DONE", mode, path, record[2]["tok_s"], flush=True)
    return record


def common_protocol(manifest):
    config = dict(manifest["config"])
    config.pop("compilation_config")
    config.pop("speculative_config", None)
    return ([manifest[key] for key in SHARED], list(manifest["inputs"].items()), config)


def report(root, prior):
    rows, found = [], {}
    for repeat in (1, 2, 3):
        peers = []
        for mode in MODES:
            record = latest(root, prior, mode, BATCH, repeat)
            if record is None:
                continue
            path, manifest, timing = record
            peers.append(common_protocol(manifest))
            before, after = timing["selection_before"], timing["selection_after"]
            row = dict(config=mode, repeat=repeat, reused=mode in REUSE,
                       receipt=str(path), tok_s=timing["tok_s"], seconds=timing["seconds"],
                       committed=timing["committed"], ms_per_round=timing["seconds"]*1000/STEPS,
                       tokens_per_request_per_round=timing["committed"]/(STEPS*BATCH),
                       peak_reserved_bytes=timing["peak_reserved_bytes"], blocks=read(path/"capacity.json")["blocks"],
                       refreshes=after["refreshes"]-before["refreshes"] if after else None,
                       manifest_sha256=digest(path/"manifest.json"), timing_sha256=digest(path/"timing.json"))
            found[mode, repeat] = row
            rows.append(row)
        assert all(signature == peers[0] for signature in peers)
    pairs = []
    for mode, reference in COMPARISONS:
        ratios = [dict(repeat=j, ratio=found[mode,j]["tok_s"]/found[reference,j]["tok_s"])
                  for j in (1,2,3) if (mode,j) in found and (reference,j) in found]
        pairs.append(dict(config=mode, control=reference, repeat_ratios=ratios,
                          mixed_time=(mode in REUSE) != (reference in REUSE),
                          median=median(r["ratio"] for r in ratios) if ratios else None))
    table = {}
    for mode in MODES:
        points = [p for p in rows if p["config"] == mode]
        table[mode] = dict(n=len(points), throughput_by_repeat=[p["tok_s"] for p in points],
                           median_tok_s=median(p["tok_s"] for p in points) if points else None,
                           median_ms_per_round=median(p["ms_per_round"] for p in points) if points else None)
    save(root/"summary.json", dict(expected=18, completed=len(rows), reused=sum(p["reused"] for p in rows),
                                 context=LENGTH, batch=BATCH, steps=STEPS, table=table, paired=pairs))
    if rows:
        pending = root/"timing.tmp"
        with pending.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        pending.replace(root/"timing.csv")
    print("VERIFIED", len(rows), "/ 18", flush=True)


def probe(root, prior):
    results = {}
    for mode in ("fp-F", "lq-F"):
        try:
            path, manifest, timing = execute(root, prior, mode, PROBE_BATCH, 1)
            pool = read(path/"capacity.json")
            results[mode] = dict(status="ok", receipt=str(path), tok_s=timing["tok_s"],
                                 active_rows=timing["active_rows"], blocks=pool["blocks"], groups=pool["groups"],
                                 refreshes=read(path/"refresh_kernel.json")["timed_refreshes"],
                                 peak_reserved_bytes=timing["peak_reserved_bytes"])
        except subprocess.CalledProcessError as e:
            latest_attempt = sorted(point(root, mode, PROBE_BATCH, 1).glob("*/exit.json"))[-1]
            log = latest_attempt.parent.with_suffix(".log")
            problems = [line for line in log.read_text().splitlines() if "Error" in line or "memory" in line.lower()]
            results[mode] = dict(status="failed", returncode=e.returncode, receipt=str(latest_attempt.parent),
                                 last_error=problems[-5:])
        save(root/"capacity-probe.json", dict(batch=PROBE_BATCH, context=LENGTH, repeats=1, cases=results))
    assert all(r["status"] == "ok" for r in results.values()), results


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("prior", type=Path)
    cli.add_argument("--report-only", action="store_true")
    args = cli.parse_args()
    assert (args.prior/"logs/formal.exit").read_text().strip() == "0"
    assert read(args.prior/"summary.json")["completed"] == 12
    root, prior = args.root, args.prior
    report(root, prior)
    if args.report_only:
        return
    qualification = {}
    for mode in ("fp-A", "lq-A", "fp-B", "fp-F"):
        path, _, _ = execute(root, prior, mode, 2, 0)
        qualification[mode] = dict(receipt=str(path), precision_sha256=digest(path/"precision_probe.json"))
        save(root/"qualification/precision.json", qualification)
    for repeat, order in enumerate(ORDERS, start=1):
        for mode in order:
            execute(root, prior, mode, BATCH, repeat)
            report(root, prior)
    assert read(root/"summary.json")["completed"] == 18
    probe(root, prior)


if __name__ == "__main__":
    main()
