"""Attempt paired GDN F2048 points and preserve genuine capacity failures."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import median
import subprocess
import sys
import time

from case import BASE, HERE, POOL_TOO_SMALL, STEPS, UUID, WARM, WIDTH, load_inputs, read, save


ORDERS = (("fp", "lq"), ("lq", "fp"), ("fp", "lq"))
CAPACITY_FAILURES = {"kv_pool_block_limit", "device_memory"}
MEMORY_ERROR = re.compile(
    r"cuda out of memory|OutOfMemoryError|no available memory for the cache blocks"
    r"|not enough .*?(?:cache blocks|KV cache)|insufficient .*?device memory", re.I)
CAPTURE_SHAPES = list(range(3, 32, 4))


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def validate(out, manifest, timing, length, batch, precision, repeat, cache_bytes, base):
    assert (manifest["precision"], manifest["strategy"], manifest["batch"], manifest["repeat"]) == (
        precision, "F", batch, repeat)
    assert manifest["uuid"].lower().removeprefix("gpu-") == UUID
    assert (manifest["context"], manifest["steps"], manifest["warm_min"], manifest["width"]) == (
        length, STEPS, WARM, WIDTH)
    _, inputs, digest = load_inputs(base, "gdn", length, batch)
    assert list(manifest["inputs"].items()) == list(inputs.items()) and manifest["frozen_book_sha256"] == digest
    config = manifest["config"]
    assert config["compilation_config"] == dict(cudagraph_mode="FULL_DECODE_ONLY",
                                                cudagraph_capture_sizes=[batch * WIDTH])
    assert config["tensor_parallel_size"] == 1 and config["dtype"] == "bfloat16"
    assert config["speculative_config"] == dict(method="mtp", num_speculative_tokens=3)
    assert config.get("kv_cache_memory_bytes") == cache_bytes
    assert not config["enable_prefix_caching"]
    assert not manifest["diagnostic"]
    binding = manifest["f_capacity"]
    assert binding["source_sha256"] == sha(HERE / "case.py")
    assert binding["recurrent_path"] == ("shared_w16" if precision == "lq" else "native_fp32")
    state_path = read(out / "state_graph_capture.json")
    assert state_path["precision"] == precision and len(state_path["layers"]) == 24
    layers = state_path["layers"]
    if precision == "lq":
        assert state_path["implementation"] == "author_leapquant_shared_w16"
        assert all(v["window"] == 16 and v["rank"] == 4 and v["candidate_slots"] == [batch, WIDTH]
                   and (v["codes"], v["scales"], v["compensation"]) == (
                       "torch.int8", "torch.float32", "torch.float16") for v in layers.values())
    else:
        assert state_path["implementation"] == "native_vllm_gdn"
        assert all(v["dtype"] == "torch.float32" and v["candidate_slots"] == [batch, WIDTH]
                   for v in layers.values())
    assert timing["active_rows"] == [[batch, batch * WIDTH, STEPS]] and not timing["preemptions"]
    assert timing["graph_replays_per_round"] == [4] * STEPS
    count = timing["committed"]
    assert count == sum(timing["per_round"]) == sum(v["count"] for v in timing["outputs"].values())
    assert timing["tok_s"] == count / timing["seconds"]
    assert batch * STEPS <= count <= batch * STEPS * WIDTH
    target = read(out / "target_verifier.json")
    before, after = (target[key] for key in ("before", "after"))
    for state in (before, after):
        assert state["splits"] == 16 and state["verification_width"] == WIDTH
        assert state["layer_ids"] == CAPTURE_SHAPES and state["batch"] == batch
    for layer, after_stats in after["layers"].items():
        old = before["layers"][layer]
        assert after_stats["full_batch_rounds"] - old["full_batch_rounds"] == STEPS
        assert after_stats["rounds"] - old["rounds"] == STEPS
        assert after_stats["last_query_widths"] == [WIDTH] * batch
        assert min(after_stats["last_sequence_lengths"]) >= length
    before_f, after_f = timing["selection_before"], timing["selection_after"]
    assert before_f["initial"] == after_f["initial"] == batch
    assert before_f["budget"] == after_f["budget"] == 2048
    assert after_f["last_refresh"]["source"] == "target"
    assert after_f["dense_decode_reads"] == before_f["dense_decode_reads"]
    assert after_f["refreshes"] > before_f["refreshes"]
    for key in ("indexed_forwards", "replays"):
        a, b = (state["draft_graph"][key] for state in (before_f, after_f))
        assert [end - start for start, end in zip(a, b)] == [STEPS] * 3
    stage = read(out / "stage0_kernel.json")
    assert stage["capture_calls"] == [dict(requests=batch, packed=batch * 4, heads=16,
                                           kv_heads=4, width=2052)]
    telemetry = read(out / "capacity_admission.json")
    plan = read(out / "capacity_plan.json")
    assert plan["capacity_block_count"] == telemetry["capacity_block_count"]
    assert plan["physical_kv_pool_bytes"] == telemetry["physical_kv_pool_bytes"]
    assert telemetry["kv_backing_allocations"] == 1 and not plan["allocated"]
    assert telemetry["currently_possible_by_block_count"]
    assert telemetry["graph_captured"] == [batch * WIDTH]
    return dict(tok_s=timing["tok_s"], seconds=timing["seconds"], committed=count,
                ms_per_round=timing["seconds"] * 1000 / STEPS,
                tokens_per_request_per_round=count / (STEPS * batch),
                proposed=batch * STEPS * (WIDTH - 1),
                draft_accepted=count - batch * STEPS,
                peak_reserved_bytes=timing["peak_reserved_bytes"],
                refreshes=after_f["refreshes"] - before_f["refreshes"],
                manifest_sha256=sha(out / "manifest.json"), timing_sha256=sha(out / "timing.json"),
                input_order_sha256=sha256(json.dumps(manifest["inputs"]).encode()).hexdigest())


class Matrix:
    def __init__(self, args):
        self.args = args
        self.attempts = []
        self.pool_decisions = []
        if args.resume:
            previous = read(args.out / "summary.json")
            for row in previous["attempts"]:
                if row["returncode"] == 0:
                    self.verify_success(row)
                self.attempts.append(row)

    def verify_success(self, row):
        out, log = Path(row["receipt"]), Path(row["log"])
        row.pop("detail", None)
        try:
            assert read(out / "exit.json")["returncode"] == 0
            lines = log.read_text(errors="replace").splitlines()
            start, = [i for i, line in enumerate(lines) if line == "CLOCK_START"]
            end, = [i for i, line in enumerate(lines) if line.startswith("DONE ")]
            if end <= start:
                raise RuntimeError("Invalid timing boundaries in the execution log")
            if any(mark in line for line in lines[start + 1:end] for mark in (
                    "JIT compilation", "autotuning benchmark", "Autotuning kernel")):
                raise RuntimeError("Kernel compilation or tuning inside the 64 measured rounds")
            row.update(validate(out, read(out / "manifest.json"), read(out / "timing.json"),
                                row["context"], row["batch"], row["precision"], row["repeat"],
                                row["explicit_kv_cache_memory_bytes"], self.args.base), status="accepted")
        except (AssertionError, KeyError, IndexError, OSError, RuntimeError, ValueError) as error:
            row.update(status="receipt_failed", detail=repr(error))

    def attempt(self, length, batch, precision, repeat, cache_bytes=None):
        pair = f"l{length}-b{batch}-r{repeat}-{precision}"
        for previous in self.attempts:
            key = (previous["context"], previous["batch"], previous["precision"],
                   previous["repeat"], previous["explicit_kv_cache_memory_bytes"])
            if key == (length, batch, precision, repeat, cache_bytes):
                print("RESUME", pair, previous["status"], previous.get("tok_s"), flush=True)
                return previous
        out = self.args.out / "cases" / pair / str(time.time_ns())
        out.parent.mkdir(parents=True, exist_ok=True)
        log = out.with_suffix(".log")
        command = [sys.executable, "-B", "-u", str(HERE / "case.py"),
                   "--length", str(length), "--batch", str(batch), "--precision", precision,
                   "--repeat", str(repeat), "--base", str(self.args.base), "--out", str(out)]
        if cache_bytes is not None:
            command.extend(("--kv-cache-bytes", str(cache_bytes)))
        print("START", pair, out, flush=True)
        with log.open("x") as stream:
            result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=False)
        out.mkdir(exist_ok=True)
        save(out / "exit.json", dict(returncode=result.returncode, argv=command))
        log_text = log.read_text(errors="replace")
        row = dict(context=length, batch=batch, precision=precision, repeat=repeat,
                   explicit_kv_cache_memory_bytes=cache_bytes, receipt=str(out), log=str(log),
                   returncode=result.returncode)
        admission = out / "capacity_admission.json"
        if admission.exists():
            row["capacity_admission"] = read(admission)
        plan = out / "capacity_plan.json"
        if plan.exists():
            row["capacity_plan"] = read(plan)
        if result.returncode == 0:
            self.verify_success(row)
        elif (result.returncode == POOL_TOO_SMALL
                and row.get("capacity_admission", {}).get("currently_possible_by_block_count") is False):
            row.update(status="kv_pool_block_limit", detail=log_text.split("CAPACITY_BLOCK_POOL")[-1].splitlines()[0])
        elif MEMORY_ERROR.search(log_text):
            errors = [line for line in log_text.splitlines() if MEMORY_ERROR.search(line)]
            row.update(status="device_memory", detail=errors[-1])
        else:
            row.update(status="failed", detail="\n".join(log_text.splitlines()[-15:]))
        self.attempts.append(row)
        self.report()
        print(row["status"].upper(), pair, row.get("tok_s", row.get("detail")), flush=True)
        return row

    def group(self, length, batch, cache_bytes=None):
        for repeat, order in enumerate(ORDERS, start=1):
            peers = [self.attempt(length, batch, precision, repeat, cache_bytes) for precision in order]
            failures = {row["status"] for row in peers} - {"accepted"}
            if failures:
                if not failures <= CAPACITY_FAILURES:
                    raise RuntimeError(f"Unqualified engine/protocol at {length}/{batch}, see attempt receipts")
                return False, peers
        return True, peers

    def common_pool_after_observation(self, peers):
        """Size a retry only from both live profiles; leave the workload unchanged."""
        admissions = [row.get("capacity_admission") for row in peers]
        if any(item is None for item in admissions):
            decision = dict(retry=False, reason="both engines did not produce a live pool receipt")
        elif any(a["live_w16_aux_bytes_per_block"] is None for a in admissions):
            decision = dict(retry=False, reason="did not observe the live W16 allocations for the physical bound")
        elif len({a["physical_kv_bytes_per_block"] for a in admissions}) != 1:
            decision = dict(retry=False, reason="different physical pool layout")
        else:
            per_block = admissions[0]["physical_kv_bytes_per_block"]
            # Measure the actual unavailable entries (typically a single null
            # block) and add them to the coordinator's required lower bound.
            blocks = max(a["required_lower_bound_blocks"] + a["unavailable_blocks"] for a in admissions)
            estimates = []
            for row, a in zip(peers, admissions, strict=True):
                delta = blocks - a["capacity_block_count"]
                growth = delta * (per_block + a["live_w16_aux_bytes_per_block"])
                estimates.append(dict(precision=row["precision"], actual_blocks=a["capacity_block_count"],
                                      requested_blocks=blocks, measured_free_bytes=a["memory"]["free_bytes"],
                                      extra_live_bytes_lower_estimate=growth,
                                      estimated_free_after_pool_bytes=a["memory"]["free_bytes"] - growth))
            possible = all(row["estimated_free_after_pool_bytes"] > 0 for row in estimates)
            decision = dict(retry=possible, explicit_kv_cache_memory_bytes=per_block * blocks,
                            estimates=estimates,
                            note="live-device accounting; success requires a real full-batch run")
        self.pool_decisions.append(decision)
        self.report()
        print("POOL_DECISION", json.dumps(decision), flush=True)
        return decision.get("explicit_kv_cache_memory_bytes") if decision.get("retry") else None

    def run(self):
        self.group(4096, 256)
        okay, _ = self.group(8192, 256)
        if not okay:
            okay128, peers = self.group(8192, 128)
            if not okay128:
                cache_bytes = self.common_pool_after_observation(peers)
                if cache_bytes is not None:
                    self.group(8192, 128, cache_bytes)

    def report(self):
        rounds = []
        grouped = {}
        for row in self.attempts:
            if row["status"] != "accepted":
                continue
            key = row["context"], row["batch"], row["explicit_kv_cache_memory_bytes"], row["repeat"]
            grouped.setdefault(key, {})[row["precision"]] = row
        for (length, batch, memory, repeat), cells in grouped.items():
            if len(cells) != 2:
                continue
            fp, lq = cells["fp"], cells["lq"]
            if fp["input_order_sha256"] != lq["input_order_sha256"]:
                raise RuntimeError("Paired precisions did not use exactly the same frozen input order")
            rounds.append(dict(context=length, batch=batch, explicit_kv_cache_memory_bytes=memory,
                               repeat=repeat, fp_tok_s=fp["tok_s"], lq_tok_s=lq["tok_s"],
                               speedup_lq_over_fp=lq["tok_s"]/fp["tok_s"],
                               fp_tokens_per_request_per_round=fp["tokens_per_request_per_round"],
                               lq_tokens_per_request_per_round=lq["tokens_per_request_per_round"]))
        points = []
        by_point = {}
        for row in rounds:
            key = row["context"], row["batch"], row["explicit_kv_cache_memory_bytes"]
            by_point.setdefault(key, []).append(row)
        for (length, batch, memory), peers in by_point.items():
            points.append(dict(context=length, batch=batch, explicit_kv_cache_memory_bytes=memory,
                               paired_rounds=len(peers), complete=len(peers) == len(ORDERS),
                               median_fp_tok_s=median(x["fp_tok_s"] for x in peers),
                               median_lq_tok_s=median(x["lq_tok_s"] for x in peers),
                               median_paired_speedup_lq_over_fp=median(x["speedup_lq_over_fp"] for x in peers)))
        save(self.args.out / "summary.json", dict(attempts=self.attempts, paired_rounds=rounds,
             points=points, pool_adjustment_decisions=self.pool_decisions))
        if rounds:
            path = self.args.out / "paired.tsv"
            tmp = path.with_suffix(".tmp")
            with tmp.open("w", newline="") as stream:
                tabs = csv.DictWriter(stream, list(rounds[0]), delimiter="\t")
                tabs.writeheader()
                tabs.writerows(rounds)
            tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    matrix = Matrix(args)
    try:
        matrix.run()
    finally:
        matrix.report()


if __name__ == "__main__":
    main()
