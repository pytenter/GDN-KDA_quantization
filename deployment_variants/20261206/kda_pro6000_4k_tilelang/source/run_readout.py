"""Run and verify the isolated KDA 4K comparison using the existing SGLang runner."""
from argparse import ArgumentParser
from array import array
from hashlib import sha256
import csv
import fcntl
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
import time
import os

from point_receipts import disposition, write

ROOT = Path(__file__).resolve().parents[1]
UUID = os.environ.get("PRO_GPU_UUID")
STEPS = 64
BATCHES = (32, 128, 256)
PRECISIONS = ("native_fp32", "dense", "direct")


def read(path):
    return json.loads(path.read_text())


def fingerprint(p):
    return sha256(p.read_bytes()).hexdigest()


def comparable_worker(previous, current):
    # The controller is fingerprinted for provenance. It is not imported by the model worker.
    return {k:v for k,v in previous.items() if k != "run_readout.py"} == {
        k:v for k,v in current.items() if k != "run_readout.py"}


def force_tokens(book, cases):
    forced = {}
    manifest = {}
    for case in cases:
        entry = book["inputs"][case]["inputs"]
        longer = ROOT / f"inputs/ling_tokens/{case}.32K.u32"
        assert fingerprint(longer) == entry["32K"]["sha256"]
        start = entry["4096"]["n"]
        forced[case] = list(array("I", longer.read_bytes()))[start : start + 128]
        assert len(forced[case]) == 128
        manifest[case] = dict(source_sha256=entry["32K"]["sha256"], start=start,
                              continuation_sha256=sha256(array("I", forced[case]).tobytes()).hexdigest())
    write(ROOT / "qualification/forced.json", forced)
    write(ROOT / "qualification/forced_manifest.json", manifest)


def worker_environment(mode, batch, phase, evidence):
    return dict(os.environ, PRO_MODEL="kda", PRO_PRECISION="fp" if mode == "native_fp32" else "lq",
                PRO_KDA_ORDINARY_STEP="dense" if mode == "native_fp32" else mode, PRO_POLICY="A",
                PRO_BATCH=str(batch), PRO_PHASE=phase, PRO_STEPS=str(STEPS), GDN_EVIDENCE=str(evidence),
                PRO_READOUT_LOGITS="1" if phase == "qual" else "0", DRAFT_KV_POLICY="A", DRAFT_KV_BUDGET="0",
                CUDA_VISIBLE_DEVICES=UUID, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4")


def validate_point(evidence, cases, mode, phase, batch, repeat, expected_hashes):
    checked = disposition(evidence, batch, STEPS, 1)
    if checked["status"] != "ok":
        return checked
    manifest = read(evidence / "manifest.json")
    state = read(evidence / "states.json")
    row = read(evidence / "m0.json")
    assert manifest["uuid"] == UUID and manifest["context_label"] == "4096" and manifest["groups"] == [cases]
    assert manifest["repeat"] == repeat and manifest["phase"] == phase
    assert manifest["policy"] == "A" and manifest["kda_ordinary_step"] == mode
    assert manifest["source_sha256"] == expected_hashes
    assert manifest["engine_source_commit"] == "0bcd822377da7b5718e674eaf9c870d349424dd1"
    assert manifest["fixed_rounds"] and manifest["ignore_eos"] and manifest["warm"] == 8
    assert set(row["prefix_input_tokens"].values()) == {4096}
    assert checked["total"] == batch * STEPS and row["batch_hist"] == {str(batch): STEPS}
    assert len(state["layers"]) == 18 and row["graph"] == STEPS
    if mode != "native_fp32":
        assert manifest["W16"] and state["ordinary_step"] == mode and state["native_dense_after_bind"] == 0
        assert state["persistent"]["codes"]["dtype"] == "torch.int8"
        assert state["persistent"]["decays"]["dtype"] == "torch.float32"
        assert state["persistent"]["u"]["dtype"] == "torch.float16" and state["window"] == 16
        assert len(row["w16_writes"]) == batch and set(row["w16_writes"].values()) == {4}
    else:
        assert state["dtype"] == "torch.float32" and not manifest["W16"]
    checked.update(receipt_sha256=fingerprint(evidence / "m0.json"), state_sha256=fingerprint(evidence / "states.json"),
                   output_hashes=row["output_hash"], actual_input_tokens=manifest["actual_input_tokens"])
    return checked


def point(book, batch, repeat, method, mode, phase, expected_hashes):
    cases = book["ordered"][:batch]
    assert len(cases) == len(set(cases)) == batch
    root = ROOT / ("qualification" if phase == "qual" else "attempts")
    root.mkdir(exist_ok=True)
    label = f"{method}-{mode}-b{batch}-r{repeat}"
    plan = ROOT / "results" / f"{label}.plan.json"
    if not plan.exists():
        write(plan, [cases])
    assert read(plan) == [cases]
    for evidence in sorted(root.glob(label + "-*")):
        verified = evidence / "verified.json"
        if verified.is_file():
            saved = read(verified)
            previous = saved["protocol_source_sha256"]
            comparable = previous == expected_hashes or (phase == "qual" and comparable_worker(previous, expected_hashes))
            if saved["status"] != "ok" or not comparable:
                continue
            fresh = validate_point(evidence, cases, mode, phase, batch, repeat, previous)
            assert fresh["status"] == "ok" and fresh["receipt_sha256"] == saved["receipt_sha256"]
            print("REUSE", phase, label, saved["tok_s"], flush=True)
            return saved
    evidence = root / f"{label}-{time.time_ns()}"
    evidence.mkdir()
    command = [sys.executable, "-u", str(ROOT / "source/measure.py"), str(ROOT), str(ROOT),
               str(plan), "--context", "4096", "--repeat", str(repeat)]
    env = worker_environment(mode, batch, phase, evidence)
    if subprocess.check_output(["nvidia-smi", "-i", UUID, "--query-compute-apps=pid", "--format=csv,noheader"], text=True).strip():
        raise RuntimeError("PRO 6000 has another CUDA process while the lease is held")
    started = time.time()
    print("START", phase, label, evidence.name, flush=True)
    with (evidence / "worker.log").open("wb") as log:
        result = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT)
    (evidence / "exit.code").write_text(str(result.returncode) + "\n")
    checked = validate_point(evidence, cases, mode, phase, batch, repeat, expected_hashes)
    checked.update(method=method, mode=mode, batch=batch, repeat=repeat, phase=phase, steps=STEPS,
                   path=str(evidence.relative_to(ROOT)), command=command, owner_rc=result.returncode,
                   protocol_source_sha256=expected_hashes, plan_sha256=fingerprint(plan),
                   start_unix=started, end_unix=time.time())
    write(evidence / "verified.json", checked)
    print("DONE", phase, label, checked["status"], checked.get("tok_s"), flush=True)
    if phase == "formal":
        with (ROOT / "results/attempts.jsonl").open("a") as rows:
            rows.write(json.dumps(checked, allow_nan=False) + "\n")
    return checked


def check_real_layer(mode, book, hashes):
    directory = ROOT / "qualification" / f"real-layer-{mode}"
    evidence = directory / "same_state_layer.json"
    if not evidence.is_file() or not (directory / "exit.code").is_file():
        return None
    metadata = read(directory / "manifest.json")
    earlier = metadata["source_sha256"]
    assert comparable_worker(earlier, hashes)
    receipt = validate_point(directory, book["ordered"][:2], mode, "qual", 2, 0, earlier)
    assert receipt["status"] == "ok" and read(evidence)["passed"]
    return dict(path=str(evidence.relative_to(ROOT)), sha256=fingerprint(evidence), receipt_sha256=receipt["receipt_sha256"])


def compare_logits(qualifications, mode, same_state):
    import torch

    records = {key: torch.load(ROOT / qualifications[key]["path"] / "fixed_logits.pt", map_location="cpu", weights_only=True)
               for key in ("native_fp32", "dense", mode)}
    diffs = {}
    for case, legacy in records["dense"].items():
        candidate, fp = records[mode][case], records["native_fp32"][case]
        assert all(case_record["forced_ids"] == legacy["forced_ids"] and case_record["positions"] == legacy["positions"]
                   for case_record in (candidate, fp))
        t, d, f = (r["logits"].float() for r in (candidate, legacy, fp))
        assert all(torch.isfinite(a).all().item() for a in (t, d, f))
        f_norm = f.norm().item()
        delta_fp = (t - f).norm().item() / f_norm
        old_fp = (d - f).norm().item() / f_norm
        paired = (t - d).norm().item() / d.norm().item()
        delta_ids = (t.argmax(dim=1) != d.argmax(dim=1)).nonzero().flatten().tolist()
        against_common_fp = delta_fp <= max(old_fp * 1.25, old_fp + .0025)
        within_initial_direct_l2 = paired <= .02
        proven_same_state = same_state is not None and not delta_ids
        diffs[case] = dict(steps=len(legacy["positions"]), versus_dense_l2=paired, versus_fp_l2=delta_fp,
                           dense_versus_fp_l2=old_fp, max_absolute=(t - d).abs().max().item(),
                           greedy_mismatch_positions=[legacy["positions"][j] for j in delta_ids],
                           fixed_positions=legacy["positions"],
                           within_initial_direct_l2=within_initial_direct_l2, within_common_fp_tolerance=against_common_fp,
                           passes=against_common_fp and (within_initial_direct_l2 or proven_same_state))
    return dict(mode=mode, all_finite=True, same_state_check=same_state, cases=diffs, passed=all(v["passes"] for v in diffs.values()))


def summaries(rows, direct, output):
    per_point = {(r["batch"], r["repeat"], r["method"]): r for r in rows if r["status"] == "ok"}
    paired, table = [], []
    for batch in BATCHES:
        for repeat in range(1, 4):
            if not all((batch, repeat, method) in per_point for method in PRECISIONS):
                continue
            fp, old, new = (per_point[batch, repeat, method] for method in PRECISIONS)
            equal = sum(new["output_hashes"][rid] == digest for rid, digest in old["output_hashes"].items())
            paired.append(dict(batch=batch, repeat=repeat, fp_tok_s=fp["tok_s"], old_tok_s=old["tok_s"],
                               direct_tok_s=new["tok_s"], direct_over_fp=new["tok_s"] / fp["tok_s"],
                               direct_over_old=new["tok_s"] / old["tok_s"], old_over_fp=old["tok_s"] / fp["tok_s"],
                               old_direct_same_output=equal, total_requests=batch, evidence=[fp["path"], old["path"], new["path"]]))
        group = [p for p in paired if p["batch"] == batch]
        if group:
            stats = {name: dict(median=median(p[name] for p in group), low=min(p[name] for p in group), high=max(p[name] for p in group))
                     for name in ("fp_tok_s", "old_tok_s", "direct_tok_s", "direct_over_fp", "direct_over_old", "old_over_fp")}
            table.append(dict(batch=batch, pairs=len(group), output_matches=sum(p["old_direct_same_output"] for p in group),
                              requests=sum(p["total_requests"] for p in group), **stats))
    write(output / "summary.json", dict(direct_implementation=direct, completed=len(per_point), expected=27,
                                        paired=len(paired), table=table, observations=paired))
    fields = ("method", "mode", "batch", "repeat", "status", "total", "elapsed", "tok_s", "graph_steps", "peak_allocated_bytes",
              "peak_reserved_bytes", "owner_rc", "receipt_sha256", "path")
    with (output / "timing.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = ArgumentParser()
    parser.add_argument("--slot-qualification", type=Path, required=True)
    parser.add_argument("--modes", nargs="+", choices=("direct", "mma", "tilelang"))
    parser.add_argument("--qualification-only", action="store_true")
    args = parser.parse_args()
    if not UUID or UUID != os.environ.get("CUDA_VISIBLE_DEVICES"):
        parser.error("Set PRO_GPU_UUID and use source/launch.sh to bind CUDA_VISIBLE_DEVICES")
    slot_check = read(args.slot_qualification)
    order = args.modes or slot_check["order_by_geometric_mean_layer_time"]
    tested = {mode: {row["gate"] for row in slot_check["checks"] if row["mode"] == mode and row["pass_"]} for mode in order}
    assert order and all(gates == {None, -5.} for gates in tested.values())
    hashes = {src.name:fingerprint(src) for src in sorted((ROOT / "source").glob("*.py"))}
    book = read(ROOT / "inputs/ling_prompts.json")
    force_tokens(book, book["ordered"][:2])
    print("Waiting for PRO 6000 lease", flush=True)
    with Path(os.environ["PRO_GPU_LOCK"]).open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        print("PRO 6000 lease acquired", flush=True)
        qualification = {mode: point(book, 2, 0, mode, mode, "qual", hashes) for mode in PRECISIONS[:2]}
        assert all(p["status"] == "ok" for p in qualification.values()), qualification
        direct = None
        for mode in order:
            candidate = point(book, 2, 0, "direct", mode, "qual", hashes)
            qualification[mode] = candidate
            if candidate["status"] == "ok":
                same_state = check_real_layer(mode, book, hashes)
                numerical = compare_logits(qualification, mode, same_state)
                write(ROOT / "qualification" / f"final_fixed_logits_{mode}.json", numerical)
                if numerical["passed"]:
                    direct = mode
                    if not args.qualification_only:
                        break
        if args.qualification_only:
            print("Finished fixed-model diagnostics", flush=True)
            return
        if not direct:
            raise RuntimeError("No direct-readout kernel passed the fixed-logit and same-state checks")
        write(ROOT / "results/manifest.json", dict(steps=STEPS, warm_steps=8, sizes=BATCHES, repeats=3,
              gpu=UUID, implementation=direct, candidates=order, qualification=qualification,
              slot_qualification_sha256=fingerprint(args.slot_qualification), inputs_sha256=fingerprint(ROOT / "inputs/ling_prompts.json"),
              source_sha256=hashes, order="three rotations within each batch", prefix_tokens=4096, spec=False))
        rows = []
        for i, batch in enumerate(BATCHES):
            for repeat in range(1, 4):
                rotation = (i + repeat - 1) % 3
                for method in PRECISIONS[rotation:] + PRECISIONS[:rotation]:
                    rows.append(point(book, batch, repeat, method, direct if method == "direct" else method, "formal", hashes))
                    summaries(rows, direct, ROOT / "results")
        assert all(row["status"] == "ok" for row in rows), "See attempt receipts for missing points"
        print("COMPLETE", len(rows), flush=True)


if __name__ == "__main__":
    main()
