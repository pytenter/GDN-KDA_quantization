"""Serial, resumable launcher and receipt collector for the 4K/8K matrix."""

import argparse
from collections import deque
import csv
import fcntl
from hashlib import sha256
import json
from math import ceil, isclose, isfinite
from pathlib import Path
import re
from statistics import median
import subprocess
import sys
import time

from measure import STEPS, WARM, adaptation_hashes, kda_cache_bytes, save


HERE = Path(__file__).resolve().parent
MODES = [(precision, strategy) for strategy in "ABF" for precision in ("fp", "lq")]
BATCHES = (32, 128, 256)
INITIAL_MEASURE_SHA = "ec8602f8ab844371ccee6e1da6b2374871c435e1031d481dad332b5253ba5695"
CAPACITY_MEASURE_SHA = "83c861d3eae5b18bbaa34032f7b83a4ca89e43aa681feaf3a32f97f055e492fd"


def case_name(case):
    model, precision, strategy, length, batch, repeat = case
    return f"{model}-{precision}-{strategy}-{length}-b{batch}-r{repeat}"


def read(path):
    return json.loads(path.read_bytes())


def verified(attempt, case, diagnostic):
    if not (attempt/"exit.json").exists() or not (attempt/"timing.json").exists():
        return None
    if read(attempt/"exit.json")["returncode"] != 0:
        return None
    manifest = read(attempt/"manifest.json")
    timing = read(attempt/"timing.json")
    model, precision, strategy, length, batch, repeat = case
    assert (manifest["model"], manifest["precision"], manifest["strategy"], manifest["context"],
            manifest["batch"], manifest["repeat"], manifest["diagnostic"]) == (*case, diagnostic)
    width = 1 if strategy == "A" else 4
    assert timing["active_rows"] == [[batch, batch*width, STEPS]]
    replays = timing.get("graph_replays_per_round")
    if replays is None and not diagnostic:
        return None
    if replays is not None:
        assert len(replays) == STEPS and sum(replays) == timing["graph_replays"]
        assert diagnostic or min(replays) >= 1
    assert timing["preemptions"] == 0
    assert len(manifest["inputs"]) == batch and all(p["tokens"] == length for p in manifest["inputs"].values())
    committed, seconds = timing["committed"], timing["seconds"]
    emitted = timing["per_round"]
    assert len(emitted) == STEPS and all(batch <= count <= batch*width for count in emitted)
    assert timing["outputs"].keys() == manifest["inputs"].keys()
    assert committed == sum(emitted) == sum(r["count"] for r in timing["outputs"].values())
    assert isfinite(seconds) and seconds > 0 and isclose(committed/seconds, timing["tok_s"], rel_tol=1e-12)
    if model == "kda" and strategy != "A" and (HERE/"kda_mla_graph.py").is_file():
        if not (attempt/"target_mla_graph.json").is_file():
            return None
        evidence = read(attempt/"target_mla_graph.json")
        before, after = evidence["before"], evidence["after"]
        assert after["rounds"] - before["rounds"] == STEPS
        assert after["width"] == width and batch*width in after["query_shapes"]
        prefixes = after["first_request_prefixes"]
        assert len(prefixes) == width and prefixes == list(range(prefixes[0], prefixes[0]+width))
    return manifest, timing


def matching_adaptation(manifest):
    current = adaptation_hashes()
    if manifest["model"] == "kda":
        expected = kda_cache_bytes(manifest["context"], manifest["batch"])
        if manifest["config"].get("kv_cache_memory_bytes") != expected:
            return False
    # The initial runner only differs by the KDA 8K batch-256 pool sizing
    # checked above. All other cells retain the original measured receipts.
    receipt = manifest["adaptation_sha256"]
    timing_source = receipt.get("measure.py")
    compatible = current["measure.py"] == CAPACITY_MEASURE_SHA and timing_source == INITIAL_MEASURE_SHA
    if timing_source != current["measure.py"] and not compatible:
        return False
    names = []
    if manifest["precision"] == "lq":
        names.append("gdn_verify.py")
        if manifest["model"] == "kda":
            names.append("ling_kda.py")
    if manifest["strategy"] == "F":
        names.extend(("rift_vllm.py", "rift_indices.py", "rift_indexed_attention.py"))
    if manifest["model"] == "kda" and manifest["strategy"] != "A" and (HERE/"kda_mla_graph.py").is_file():
        names.extend(("measure_kda.py", "kda_mla_graph.py"))
    return all(receipt.get(name) == current[name] for name in names)


def capacity_rejection(attempt):
    path = attempt/"capacity.json"
    if not path.is_file():
        return None
    cfg = read(attempt/"manifest.json")
    pool = read(path)
    tokens = cfg["context"] + WARM - 1
    groups = {}
    for index, group in enumerate(pool["groups"]):
        kind = group["type"]
        if kind == "MambaSpec":
            needed = 1 + group["speculative_blocks"]
        elif kind in ("FullAttentionSpec", "MLAAttentionSpec"):
            needed = ceil(tokens/group["block_size"])
        else:
            return None
        groups[str(index)] = needed
    minimum = 1 + cfg["batch"]*sum(groups.values())
    if minimum <= pool["blocks"]:
        return None
    return dict(stage="after actual vLLM KV allocation", available_blocks=pool["blocks"],
                minimum_blocks=minimum, minimum_positions_per_request=tokens,
                minimum_blocks_per_request_per_group=groups, batch=cfg["batch"])



def execute(root, case, diagnostic=False):
    model, precision, strategy, length, batch, repeat = case
    point = root/("smoke" if diagnostic else "formal")/case_name(case)
    point.mkdir(parents=True, exist_ok=True)
    for folder in sorted(point.iterdir()):
        result = verified(folder, case, diagnostic)
        if result and matching_adaptation(result[0]):
            print("REUSE", folder, flush=True)
            return True
        if not diagnostic and (folder/"exit.json").is_file() and (folder/"manifest.json").is_file():
            if matching_adaptation(read(folder/"manifest.json")):
                status, _ = failure_details(folder/"exit.json")
                if status in ("capacity_rejected", "oom", "illegal_access"):
                    print("RETAIN", case_name(case), status, folder, flush=True)
                    return False
    attempt = point/str(time.time_ns())
    log = attempt.with_suffix(".log")
    entry = "measure_kda.py" if model == "kda" and strategy != "A" and (HERE/"kda_mla_graph.py").is_file() else "measure.py"
    argv = [sys.executable, "-u", str(HERE/entry), "--model", model, "--precision", precision,
            "--strategy", strategy, "--length", str(length), "--batch", str(batch),
            "--repeat", str(repeat), "--out", str(attempt)]
    if diagnostic:
        argv += ["--diagnostic"]
    print("START", case_name(case), attempt, flush=True)
    with log.open("w") as stream:
        with subprocess.Popen(argv, stdout=stream, stderr=subprocess.STDOUT) as proc:
            while proc.poll() is None:
                reject = capacity_rejection(attempt)
                if reject is not None:
                    save(attempt/"capacity_rejection.json", reject)
                    proc.terminate()
                    break
                time.sleep(0.5)
            proc.wait()
    attempt.mkdir(exist_ok=True)
    save(attempt/"exit.json", dict(returncode=proc.returncode, argv=argv, log=str(log)))
    result = verified(attempt, case, diagnostic)
    print("DONE" if result else "FAILED", case_name(case),
          result[1]["tok_s"] if result else proc.returncode, flush=True)
    return bool(result)


def matching_smokes(root, model, precision, strategy):
    case = (model, precision, strategy, 4096, 2, 0)
    folder = root/"smoke"/case_name(case)
    return [p for p in sorted(folder.glob("*/"))
            if (proof := verified(p, case, True)) and matching_adaptation(proof[0])]


def replay_matches(bundle, folder):
    fields = {"manifest.json", "timing.json", "greedy_trace.json", "kernel_calls.json"}
    return bundle.keys() == fields and all(
        (folder/name).is_file() and sha256((folder/name).read_bytes()).hexdigest() == checksum
        for name, checksum in bundle.items()
    )


def admitted(root, model, precision, strategy):
    # Formal points require a real two-request model smoke. The author
    # speculative path additionally needs the acceptance transaction fixture.
    attempts = matching_smokes(root, model, precision, strategy)
    if not attempts:
        return False, "missing two-request engine qualification"
    if precision == "lq":
        events = read(attempts[-1]/"kernel_calls.json")["path_events"]
        phase = "ordinary" if strategy == "A" else "verify"
        wanted = "make_gdn_step" if model == "gdn" else "make_kda_step"
        if not any(e.get("phase")==phase and e.get("step")==wanted and
                   e.get("boundary_heads", 0)>0 and
                   e.get("boundary_heads")==e.get("reset_boundary_heads") for e in events):
            return False, "author step and real W16 flush not verified"
        if strategy != "A":
            fixture = root/"qualification"/f"{model}-rollback.json"
            if not fixture.is_file() or not read(fixture).get("trials"):
                return False, "author rollback fixture missing"
            suffix = "-mla" if model == "kda" and (HERE/"kda_mla_graph.py").is_file() else ""
            replay = root/"qualification"/f"{model}-{strategy}-engine-replay{suffix}.json"
            if not replay.is_file():
                return False, "matched sampled engine replay missing or failed"
            proof = read(replay)
            reference = matching_smokes(root, model, precision, "A")
            if (proof["gate"]["failures"] or not reference or
                    not replay_matches(proof["receipts"]["reference"], reference[-1]) or
                    not replay_matches(proof["receipts"]["candidate"], attempts[-1])):
                return False, "sampled engine replay failed or does not bind to the admitted runs"
    if strategy == "F":
        timing = read(attempts[-1]/"timing.json")
        if not timing["selection_after"] or timing["selection_after"]["refreshes"] <= timing["selection_before"]["refreshes"]:
            return False, "real target-guided selection evidence missing"
    return True, None


def cases(smoke, models, modes, lengths, batches):
    for length in lengths:
        for batch in batches:
            for repeat in range(0, 1) if smoke else (1, 2, 3):
                for model in models:
                    ordered = modes if repeat % 2 else modes[::-1]
                    for precision, strategy in ordered:
                        yield model, precision, strategy, length, batch, repeat


FAILURE_PATTERNS = (
    ("capacity_rejected", r"KV cache.*(available|insufficient)|max seq len.*KV cache"),
    ("oom", r"out of memory|OutOfMemoryError"),
    ("illegal_access", r"illegal memory access"),
    ("timeout", r"timed out|timeout"),
)


def failure_details(receipt_path):
    """Classify a worker failure from its log or a portable, bound excerpt."""
    capacity = receipt_path.parent/"capacity_rejection.json"
    if capacity.is_file():
        note = read(capacity)
        assert capacity_rejection(receipt_path.parent) == note
        return "capacity_rejected", [note]
    archived = receipt_path.with_name("failure-summary.json")
    if archived.is_file():
        record = read(archived)
        if record["exit_sha256"] != sha256(receipt_path.read_bytes()).hexdigest():
            raise ValueError(f"Failure excerpt does not match {receipt_path}")
        return record["status"], record["error"]
    exit_record = read(receipt_path)
    log_path = Path(exit_record["log"])
    if not log_path.is_file():
        return "failed", [f"Worker log unavailable (returncode {exit_record['returncode']})"]
    detected = set()
    tail = deque(maxlen=6)
    with log_path.open(errors="replace") as log:
        for line in log:
            for key, pattern in FAILURE_PATTERNS:
                if re.search(pattern, line, re.I):
                    detected.add(key)
            tail.append(line.rstrip()[:500])
    status = next((key for key, _ in FAILURE_PATTERNS if key in detected), "failed")
    return status, list(tail)


def same_protocol(lhs, rhs):
    keys = ("model", "context", "batch", "repeat", "gpu", "uuid", "vllm", "torch", "cuda",
            "tilelang", "author_commit", "author_source_sha256", "model_files", "model_runner",
            "frozen_book_sha256", "steps", "warm_min", "max_new_tokens")
    if any(lhs[key] != rhs[key] for key in keys):
        return False
    if list(lhs["inputs"].items()) != list(rhs["inputs"].items()):
        return False
    different = {"speculative_config", "compilation_config"}
    left = {k: v for k, v in lhs["config"].items() if k not in different}
    right = {k: v for k, v in rhs["config"].items() if k not in different}
    if left != right:
        return False
    return (lhs["strategy"] == "A" or rhs["strategy"] == "A" or
            (lhs["draft_files"] == rhs["draft_files"] and
             lhs["config"]["speculative_config"] == rhs["config"]["speculative_config"]))


def summarize(root):
    rows = []
    index = {}
    planned = list(cases(False, ("gdn", "kda"), MODES, (4096, 8192), BATCHES))
    for case in planned:
        model, precision, strategy, length, batch, repeat = case
        point = root/"formal"/case_name(case)
        hits = [(p, result) for p in sorted(point.glob("*/"))
                if (result := verified(p, case, False)) and matching_adaptation(result[0])]
        row = dict(model=model, precision=precision, strategy=strategy, length=length, batch=batch, repeat=repeat,
                   status="pending")
        if hits:
            path, (manifest, timing) = hits[-1]
            index[case] = manifest, timing
            row.update(status="ok", receipt=str(path.relative_to(root)), tok_s=timing["tok_s"],
                       seconds=timing["seconds"], committed=timing["committed"],
                       tok_per_request_round=timing["committed"]/(batch*STEPS), ms_per_round=timing["seconds"]*1000/STEPS,
                       peak_allocated_bytes=timing["peak_allocated_bytes"], peak_reserved_bytes=timing["peak_reserved_bytes"])
            if strategy == "F":
                row["refreshes"] = timing["selection_after"]["refreshes"]-timing["selection_before"]["refreshes"]
        else:
            failures = sorted(point.glob("*/exit.json"))
            if failures:
                status, errors = failure_details(failures[-1])
                row.update(status=status, receipt=str(failures[-1].parent.relative_to(root)),
                           error=errors)
            else:
                blocked = root/"blocked"/f"{case_name((*case[:-1], 0))}.json"
                if blocked.is_file():
                    row.update(status="blocked", error=read(blocked)["reason"])
        rows.append(row)

    pairs, cells = [], []
    scopes = [(m, n, b) for m in ("gdn", "kda") for n in (4096, 8192) for b in BATCHES]
    for model, length, batch in scopes:
        for precision, strategy in MODES:
            group = [r for r in rows if (r["model"],r["precision"],r["strategy"],r["length"],r["batch"])==
                     (model,precision,strategy,length,batch)]
            selected = [r["tok_s"] for r in group if r["status"]=="ok"]
            cells.append(dict(model=model, length=length, batch=batch, precision=precision, strategy=strategy,
                              n=len(selected), tok_s=median(selected) if selected else None,
                              statuses=[r["status"] for r in group]))
        for comparison, ref_p, ref_s in (("LQ-F/FP32-F", "fp", "F"), ("LQ-F/LQ-B", "lq", "B"),
                                          ("LQ-F/FP32-A", "fp", "A")):
            ratios = []
            for repeat in (1, 2, 3):
                lhs = index.get((model, "lq", "F", length, batch, repeat))
                rhs = index.get((model, ref_p, ref_s, length, batch, repeat))
                if lhs and rhs and same_protocol(lhs[0], rhs[0]):
                    ratios.append(dict(repeat=repeat, ratio=lhs[1]["tok_s"]/rhs[1]["tok_s"]))
            pairs.append(dict(model=model, length=length, batch=batch, comparison=comparison, repetitions=ratios,
                              median=median(r["ratio"] for r in ratios) if len(ratios)==3 else None))
    save(root/"summary.json", dict(completed=len(index), expected=len(planned), cells=cells, pairs=pairs, rows=rows))
    keys = list(dict.fromkeys(key for row in rows for key in row))
    pending = root/"timing.tmp"
    with pending.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    pending.replace(root/"timing.csv")
    report = []
    for model in ("gdn", "kda"):
        for length in (4096, 8192):
            report.extend([f"## {model.upper()} / {length} token", "",
                           "| 配置 | 32 | 128 | 256 |", "|---|---:|---:|---:|"])
            for precision, strategy in MODES:
                vals = [c for c in cells if (c["model"],c["length"],c["precision"],c["strategy"]) ==
                        (model,length,precision,strategy)]
                formatted = [f"{c['tok_s']:.3f}" if c["n"]==3 else f"{c['n']}/3" for c in vals]
                report.append("| " + " | ".join([f"{'FP32' if precision=='fp' else 'LQ'}-{strategy}", *formatted]) + " |")
            report.append("")
    (root/"tables.md").write_text("\n".join(report)+"\n")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--model", nargs="+", choices=("gdn", "kda"), default=["gdn", "kda"])
    cli.add_argument("--modes", nargs="+", choices=[p+s for p,s in MODES], default=["fpA"])
    cli.add_argument("--length", nargs="+", type=int, choices=(4096, 8192), default=[4096,8192])
    cli.add_argument("--batch", nargs="+", type=int, choices=(1,2,*BATCHES))
    cli.add_argument("--smoke", action="store_true")
    cli.add_argument("--summary", action="store_true")
    a = cli.parse_args()
    a.root.mkdir(parents=True, exist_ok=True)
    if a.summary:
        summarize(a.root)
        return
    batches = a.batch or ([1,2] if a.smoke else BATCHES)
    assert all((b in (1,2)) == a.smoke for b in batches)
    failed = set()
    with (a.root/"gpu.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for case in cases(a.smoke, a.model, [(m[:2],m[2]) for m in a.modes], a.length, batches):
            if case[:-1] in failed:
                continue
            if not a.smoke:
                allowed, reason = admitted(a.root, *case[:3])
                if not allowed:
                    print("BLOCKED", case_name(case), reason, flush=True)
                    blocked_dir = a.root/"blocked"
                    blocked_dir.mkdir(exist_ok=True)
                    save(blocked_dir/f"{case_name((*case[:-1], 0))}.json", {"reason":reason})
                    failed.add(case[:-1])
                    summarize(a.root)
                    continue
            if not execute(a.root, case, a.smoke):
                failed.add(case[:-1])
            summarize(a.root)


if __name__ == "__main__":
    main()
