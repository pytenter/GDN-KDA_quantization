"""Qualify native KDA FP32 on batched F and measure same-card FP32/LQ pairs."""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import time


HERE = Path(__file__).resolve().parent
KERNEL_RUNNER = HERE.parent / "pro6000_kda_batched_refresh"
LENGTHS = (4096, 8192)
BATCH = 64
STEPS = 64
ROUNDS = (1, 2, 3)
PRECISIONS = ("fp", "lq")
SAME = ("model", "context", "batch", "strategy", "uuid", "gpu", "vllm", "tilelang", "torch", "cuda",
        "config", "width", "steps", "max_new_tokens", "frozen_book_sha256", "author_commit",
        "author_source_sha256", "model_files", "draft_files", "inputs")
RECEIPTS = ("manifest.json", "timing.json", "state_path.json", "target_mla_graph.json",
            "batched_refresh.json", "exit.json")


def read(path):
    return json.loads(path.read_bytes())


def save(path, value):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_child(out, script, label, base, options):
    case = out / label / str(time.time_ns())
    case.parent.mkdir(parents=True, exist_ok=True)
    log = case.with_suffix(".log")
    cmd = [sys.executable, "-B", "-u", str(KERNEL_RUNNER / script),
           "--base", str(base), "--out", str(case), *options]
    print("START", label, case.name, flush=True)
    with log.open("x") as stream:
        rc = subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT, check=False).returncode
    case.mkdir(exist_ok=True)
    save(case / "exit.json", dict(returncode=rc, argv=cmd))
    return case, log, rc


def validate(path, context, precision, repeat, checking, reference):
    assert read(path / "exit.json")["returncode"] == 0
    m, t, s, a, r = map(lambda name: read(path / name), RECEIPTS[:-1])
    assert (m["context"], m["precision"], m["repeat"]) == (context, precision, repeat)
    assert all(m[key] == reference[key] for key in SAME)
    assert list(m["inputs"]) == list(reference["inputs"]) and m["warm_min"] == reference["warm_min"]
    assert m["model"] == "kda" and m["strategy"] == "F" and m["batch"] == BATCH and m["width"] == 4
    assert m["config"]["compilation_config"]["cudagraph_capture_sizes"] == [256]
    assert m["steps"] == STEPS and not m["diagnostic"]
    assert m["refresh_variant"]["arm"] == "batched"
    assert m["refresh_variant"]["mode"] == ("check" if checking else "formal")
    assert all(sha(KERNEL_RUNNER / name) == digest
               for name, digest in m["refresh_variant"]["hashes"].items())
    assert t["preemptions"] == 0 and t["active_rows"] == [[BATCH, BATCH*4, STEPS]]
    assert t["graph_replays_per_round"] == [4]*STEPS
    assert a["after"]["rounds"] - a["before"]["rounds"] == STEPS
    assert a["after"]["backend"] == "TRITON_MLA" and a["after"]["width"] == 4
    assert len(s["layers"]) == 18 and s["verification_width"] == 4 and s["precision"] == precision
    for layer in s["layers"].values():
        assert layer["target_requests"] == BATCH and layer["active_model_positions"] == BATCH*4
        assert layer["candidate_slots"] == [BATCH, 4] and layer["whole_slot_dequantize_calls"] == 0
        if precision == "fp":
            assert layer["backing_dtype"] == "torch.float32" and layer["author_decode_calls"] == 0
        else:
            assert layer["author_decode_calls"] == 4 and layer["residual_dtype"] == "torch.int8"
            assert layer["writeback_window"] == 16 and layer["rank"] == 4
    before, after = t["selection_before"], t["selection_after"]
    assert before["budget"] == after["budget"] == 2048 and before["initial"] == after["initial"] == BATCH
    assert after["refreshes"] - before["refreshes"] == r["timed_refreshes"] > 0
    assert r["mixed_serial_calls"] == r["rebinds"] == 0
    assert after["last_refresh"]["source"] == "target"
    assert after["last_refresh"]["history"] == after["last_refresh"]["query_position"] + 1
    assert [v-u for u,v in zip(before["draft_graph"]["replays"], after["draft_graph"]["replays"])] == [STEPS]*3
    assert set(t["outputs"]) == set(m["inputs"])
    assert len(t["per_round"]) == STEPS
    assert sum(t["per_round"]) == t["committed"] == sum(o["count"] for o in t["outputs"].values())
    assert math.isfinite(t["seconds"]) and t["seconds"] > 0
    assert math.isclose(t["tok_s"], t["committed"]/t["seconds"], rel_tol=1e-12)
    return m, t, r


def qualify(out, base, context, reference):
    key = out / "qualification" / f"{context}.json"
    if key.exists():
        row = read(key)
        assert all(sha(out / path) == digest for path, digest in row["files"].items())
        return row
    p, log, rc = run_child(out, "shadow_replay.py", f"qualification/{context}", base,
                           ["--length", str(context), "--precision", "fp"])
    if rc:
        raise RuntimeError(f"FP32 same-input qualification exited {rc}, see {log}")
    _, _, refresh = validate(p, context, "fp", 0, True, reference)
    proof = read(p / "same_input.json")
    assert (proof["length"], proof["batch"], proof["precision"]) == (context, BATCH, "fp")
    assert len(proof["stages"]) == 18 and len(proof["validated"]) == 6
    assert all(s["logits_exact"] and s["physical_slots_exact"] and s["kv_writes_exact"] for s in proof["stages"])
    assert all(s["requests"] == BATCH and s["selected_drafts_exact"] and s["accepted_lengths_exact"]
               and s["committed_token_ids_exact"] for s in proof["validated"])
    audit = read(p / "rank_shadow.json")
    assert not audit["mismatches"] and audit["sampled"] == refresh["shadow_exact"] > 0
    assert audit["sampled"] == sum(len(r["rows"]) for r in audit["verified"])
    files = {str(f.relative_to(out)): sha(f) for f in (p / name for name in
             (*RECEIPTS, "same_input.json", "rank_shadow.json", "replay.json"))}
    row = dict(context=context, receipt=str(p.relative_to(out)), exact_refresh_requests=audit["sampled"],
               exact_draft_stages=len(proof["stages"]), exact_target_request_rounds=BATCH*len(proof["validated"]),
               files=files)
    save(key, row)
    print("QUALIFIED", context, "refreshes", audit["sampled"], "request-rounds", row["exact_target_request_rounds"],
          flush=True)
    return row


def clock_window(log):
    lines = log.read_text(errors="replace").splitlines()
    start, = [i for i,line in enumerate(lines) if line == "CLOCK_START"]
    end, = [i for i,line in enumerate(lines) if line.startswith("DONE ")]
    assert start < end and not any("JIT compilation" in line or "Autotuning kernel" in line for line in lines[start+1:end])


def run_formal(out, base, n, precision, repeat, reference):
    path, log, rc = run_child(out, "batch_case.py", f"cases/{n}-{precision}-r{repeat}", base,
                              ["--length", str(n), "--batch", str(BATCH), "--precision", precision,
                               "--repeat", str(repeat), "--arm", "batched", "--mode", "formal"])
    row = dict(context=n, precision=precision, repeat=repeat, receipt=str(path.relative_to(out)),
               log=str(log.relative_to(out)), returncode=rc)
    try:
        _, t, _ = validate(path, n, precision, repeat, False, reference)
        clock_window(log)
        row.update(status="accepted", files={name: sha(path/name) for name in RECEIPTS})
        print("ACCEPTED", n, precision, repeat, f"{t['tok_s']:.3f} tok/s", flush=True)
    except (AssertionError, OSError, KeyError, ValueError) as exc:
        row.update(status="failed", detail=repr(exc))
        print("FAILED", n, precision, repeat, log, repr(exc), flush=True)
    return row


def rows_from(out):
    index = out / "index.jsonl"
    return {} if not index.exists() else {(r["context"], r["precision"], r["repeat"]): r
                                          for r in map(json.loads, index.read_text().splitlines())}


def summarize(out, rows):
    data, pairs = {}, []
    for key, row in sorted(rows.items()):
        if row["status"] != "accepted":
            continue
        path = out / row["receipt"]
        assert all(sha(path / name) == digest for name, digest in row["files"].items())
        t, r = (read(path / name) for name in ("timing.json", "batched_refresh.json"))
        data[key] = dict(context=key[0], precision=key[1], repeat=key[2], receipt=row["receipt"],
                         seconds=t["seconds"], committed=t["committed"], tok_s=t["tok_s"],
                         ms_per_round=1000*t["seconds"]/STEPS, tokens_per_request_round=t["committed"]/(BATCH*STEPS),
                         accepted_draft_tokens=t["committed"]-BATCH*STEPS,
                         timed_refreshes=r["timed_refreshes"], peak_reserved_gib=t["peak_reserved_bytes"]/2**30)
    if data:
        with (out / "timing.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(next(iter(data.values()))))
            writer.writeheader()
            writer.writerows(data.values())
    for n in LENGTHS:
        for r in ROUNDS:
            fp, lq = (data.get((n, precision, r)) for precision in PRECISIONS)
            if fp and lq:
                a, b = (read(out / row["receipt"] / "timing.json")["outputs"] for row in (fp, lq))
                pairs.append(dict(context=n, repeat=r, fp_tok_s=fp["tok_s"], lq_tok_s=lq["tok_s"],
                                  lq_over_fp=lq["tok_s"]/fp["tok_s"],
                                  delta_ms_per_round=lq["ms_per_round"]-fp["ms_per_round"],
                                  delta_committed_per_request_round=lq["tokens_per_request_round"]-fp["tokens_per_request_round"],
                                  same_output_segments=sum(v == b[k] for k,v in a.items())))
    (out / "paired.jsonl").write_text("".join(json.dumps(row) + "\n" for row in pairs))
    arms, comparisons = [], []
    fields = ("tok_s", "ms_per_round", "tokens_per_request_round", "timed_refreshes", "peak_reserved_gib")
    for n in LENGTHS:
        for precision in PRECISIONS:
            selected = [row for (size,p,_),row in data.items() if (size,p) == (n,precision)]
            if selected:
                arms.append(dict(context=n, precision=precision, count=len(selected),
                                 **{f: median(r[f] for r in selected) for f in fields},
                                 tok_s_range=[min(r["tok_s"] for r in selected), max(r["tok_s"] for r in selected)]))
        ratios = [r["lq_over_fp"] for r in pairs if r["context"] == n]
        if ratios:
            comparisons.append(dict(context=n, count=len(ratios), median=median(ratios), range=[min(ratios),max(ratios)]))
    save(out / "summary.json", dict(accepted=len(data), planned=12, paired=len(pairs), arms=arms, comparisons=comparisons))
    return len(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--base", type=Path)
    parser.add_argument("--prior", type=Path)
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--retry-failed", action="store_true")
    args = parser.parse_args()
    rows = rows_from(args.out)
    if args.report:
        summarize(args.out, rows)
        return
    if args.base is None or args.prior is None:
        parser.error("--base and --prior are required for GPU runs")
    prior = args.prior / "formal"
    references = {}
    for line in (prior / "index.jsonl").read_text().splitlines():
        item = json.loads(line)
        if item["arm"] == "batched_f" and item["repeat"] == 1 and item["status"] == "accepted":
            path = prior / item["receipt"] / "manifest.json"
            assert sha(path) == item["files"]["manifest.json"]
            references[item["context"]] = read(path)
    assert sorted(references) == list(LENGTHS)
    save(args.out/"manifest.json", dict(model="Ling-3.0-tiny", batch=BATCH, steps=STEPS, repeats=list(ROUNDS),
         paths=dict(fp="native_vllm_fp32", lq="author_rank4_int8_w16"),
         draft="sampled_stage0_and_three_graphs_with_gpu_batched_target_guided_refresh",
         history_budget=2048, target_history="full", context=list(LENGTHS),
         reference_inputs={n: m["inputs"] for n,m in references.items()}, prior=str(args.prior),
         source_sha256=sha(Path(__file__))))
    checks = {}
    for n in LENGTHS:
        try:
            checks[n] = qualify(args.out,args.base,n,references[n])
        except (RuntimeError, AssertionError, OSError, ValueError, KeyError) as e:
            print("QUALIFICATION_FAILED", n, repr(e), flush=True)
    save(args.out/"qualification.json", checks)
    for repeat in ROUNDS:
        for n in LENGTHS:
            if n not in checks:
                continue
            order = PRECISIONS if (repeat + LENGTHS.index(n)) % 2 else PRECISIONS[::-1]
            for precision in order:
                key = n, precision, repeat
                if key in rows and (rows[key]["status"] == "accepted" or not args.retry_failed):
                    continue
                row = run_formal(args.out,args.base,n,precision,repeat,references[n])
                with (args.out/"index.jsonl").open("a") as stream:
                    stream.write(json.dumps(row) + "\n")
                    stream.flush()
                    os.fsync(stream.fileno())
                rows[key] = row
                summarize(args.out, rows)
    if summarize(args.out, rows) != 12 or len(checks) != 2:
        raise SystemExit("Incomplete retest, see driver log and index")


if __name__ == "__main__":
    main()
