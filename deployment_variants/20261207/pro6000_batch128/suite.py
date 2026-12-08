"""Measure the fixed batch-128 matrix and independently validate each receipt."""

import argparse
import csv
from itertools import product
import json
from pathlib import Path
import shutil
from statistics import median
import subprocess
import sys
import time


HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent
sys.path.insert(1, str(SOURCE))
from pro6000_batch64 import matrix as checks
from pro6000_gdn_f_capacity.case import load_inputs, save


BATCH = 128
checks.BATCH = BATCH
STEPS = checks.STEPS
ARMS = checks.ARMS
GROUPS = ((4096, "gdn"), (4096, "kda"), (8192, "gdn"), (8192, "kda"))
REPEATS = (1, 2, 3)
POOL = {("gdn", 4096): 52 * 2**30, ("gdn", 8192): 71_893_647_360}
read, sha = checks.read, checks.sha


def pool_bytes(model, length):
    return POOL.get((model, length), 40 * 2**30)


def child(out, label, script, base, opts):
    path = out / label / str(time.time_ns())
    path.parent.mkdir(parents=True, exist_ok=True)
    log = path.with_suffix(".log")
    argv = [sys.executable, "-B", "-u", str(script), "--base", str(base), "--out", str(path), *opts]
    print("START", label, path.name, flush=True)
    with log.open("x") as stream:
        code = subprocess.run(argv, stdout=stream, stderr=subprocess.STDOUT, check=False).returncode
    path.mkdir(exist_ok=True)
    save(path/"exit.json", dict(returncode=code, argv=argv))
    return path, log, code


def validate(out, row):
    path, log = (out / row[field] for field in ("receipt", "log"))
    key = checks.key_for(row)
    model, length, strategy, precision, _ = key
    checks.validate(path, log, key)
    m, t = (read(path / name) for name in ("manifest.json", "timing.json"))
    assert m["config"]["kv_cache_memory_bytes"] == pool_bytes(model, length)
    assert m["vllm"] == "0.30.0" and m["tilelang"] == "0.1.12"
    state = read(path / ("precision_probe.json" if model == "gdn" else "state_path.json"))
    assert len(state["layers"]) == (24 if model == "gdn" else 18)
    assert state["precision"] == precision
    if model == "kda" and strategy == "F":
        r = read(path/"batched_refresh.json")
        assert r["mixed_serial_calls"] == r["rebinds"] == r["shadow_exact"] == 0
        assert r["prefill_calls"] == BATCH and r["timed_refreshes"] > 0
        assert r["timed_refreshes"] == t["selection_after"]["refreshes"]-t["selection_before"]["refreshes"]
        assert m["refresh_variant"]["mode"] == "formal"
        assert m["refresh_variant"]["arm"] == "batched"
        for name, digest in m["refresh_variant"]["hashes"].items():
            assert sha(SOURCE / "pro6000_kda_batched_refresh" / name) == digest
    return m, t


def base_row(out, path, log, key, code, origin):
    model, length, strategy, precision, repeat = key
    return dict(model=model, context=length, strategy=strategy, precision=precision,
                repeat=repeat, batch=BATCH, returncode=code, origin=origin,
                receipt=str(path.relative_to(out)), log=str(log.relative_to(out)))


def accept(out, row):
    m, t = validate(out,row)
    path = out / row["receipt"]
    row.update(status="accepted", manifest_sha256=sha(path/"manifest.json"), timing_sha256=sha(path/"timing.json"),
               input_sha256=checks.sha256(json.dumps(m["inputs"]).encode()).hexdigest(), tok_s=t["tok_s"])
    return row


def reuse_gdn_f(out, old, base, rows, journal):
    _, inputs, fixture_sha = load_inputs(base, "gdn", 8192, BATCH)
    cases = [r for r in read(old/"summary.json")["attempts"] if r["status"] == "accepted"]
    assert len(cases) == 6
    for name in ("pro6000_gdn_f_capacity/case.py", "pro6000_vllm_gdn_six/six_case.py",
                 "pro6000_vllm_lq/measure.py", "pro6000_vllm_lq/gdn_shared_verify.py",
                 "pro6000_vllm_gdn_target_split/target_adapter.py", "pro6000_vllm_lq_gdn_32k/long_case.py",
                 "pro6000_vllm_lq_fast_f_stage0/stage0_case.py", "pro6000_vllm_lq_fast_f/fast_rift.py"):
        assert sha(old/"source"/name) == sha(SOURCE/name), name
    for r in cases:
        key = "gdn", 8192, "F", r["precision"], r["repeat"]
        if key in rows and rows[key]["status"]=="accepted":
            continue
        path, log = Path(r["receipt"]), Path(r["log"])
        m = read(path/"manifest.json")
        assert m["frozen_book_sha256"] == fixture_sha and list(m["inputs"].items()) == list(inputs.items())
        assert m["f_capacity"]["source_sha256"] == sha(SOURCE/"pro6000_gdn_f_capacity/case.py")
        assert r["manifest_sha256"] == sha(path/"manifest.json") and r["timing_sha256"] == sha(path/"timing.json")
        assert r["explicit_kv_cache_memory_bytes"] == pool_bytes("gdn",8192)
        archived = out / "reused" / path.parent.name / path.name
        archived.mkdir(parents=True,exist_ok=True)
        for file in path.glob("*.json"):
            shutil.copyfile(file, archived/file.name)
        shutil.copyfile(path/"state_graph_capture.json", archived/"precision_probe.json")
        copied_log = archived.with_suffix(".log")
        shutil.copyfile(log,copied_log)
        row = base_row(out,archived,copied_log,key,r["returncode"],"verified_reuse")
        row["source_receipt"] = str(path)
        rows[key] = accept(out,row)
        checks.append_receipt(journal,row)
        print("REUSED", *key, f"{row['tok_s']:.3f}", flush=True)


def qualify_kda(out, base, precision):
    marker=out/"qualification"/f"{precision}.json"
    if marker.exists():
        row=read(marker)
        assert all(sha(out/relative)==digest for relative,digest in row["files"].items())
        return row
    p, log, code = child(out, f"qualification/{precision}",
                         SOURCE/"pro6000_kda_batched_refresh/shadow_replay.py", base,
                         ["--length","8192","--batch",str(BATCH),"--precision",precision])
    if code != 0:
        raise RuntimeError(f"Shadow validation exited {code}, see {log}")
    proof=read(p/"same_input.json")
    assert (proof["length"], proof["batch"], proof["precision"])==(8192,BATCH,precision)
    assert len(proof["stages"])==18 and len(proof["validated"])==6
    assert all(r["requests"]==BATCH and r["logits_exact"] and r["physical_slots_exact"] and r["kv_writes_exact"]
               for r in proof["stages"])
    assert all(r["requests"]==BATCH and r["selected_drafts_exact"] and r["accepted_lengths_exact"]
               and r["committed_token_ids_exact"] for r in proof["validated"])
    audit=read(p/"rank_shadow.json")
    assert not audit["mismatches"] and audit["sampled"]>0
    row=dict(precision=precision, context=8192, receipt=str(p.relative_to(out)),
             exact_refreshes=audit["sampled"], exact_request_rounds=6*BATCH,
             files={str(f.relative_to(out)):sha(f) for f in p.glob("*.json")})
    save(marker,row)
    print("QUALIFIED KDA",precision,row["exact_refreshes"],row["exact_request_rounds"],flush=True)
    return row


def attempt(out, base, key):
    model,length,strategy,precision,repeat=key
    p,log,code=child(out,f"cases/{model}-{length}-{precision}-{strategy}-r{repeat}", HERE/"run_case.py",base,
                     ["--model",model,"--length",str(length),"--strategy",strategy,"--precision",precision,
                      "--repeat",str(repeat),"--batch",str(BATCH),"--kv-cache-bytes",str(pool_bytes(model,length))])
    row=base_row(out,p,log,key,code,"new")
    try:
        accept(out,row)
    except (AssertionError, KeyError, OSError, ValueError) as e:
        tail=log.read_text(errors="replace").splitlines()
        status="oom" if any(checks.OOM.search(s) for s in tail[-100:]) else "failed"
        if code==42:
            status="kv_pool_limit"
        row.update(status=status,detail=repr(e),tail=tail[-10:])
    print(row["status"].upper(),*key, round(row["tok_s"],3) if "tok_s" in row else row["log"],flush=True)
    return row


def summarize(out, rows):
    data={}
    inputs={}
    for key,row in sorted(rows.items()):
        if row["status"]!="accepted":
            continue
        p=out/row["receipt"]
        assert sha(p/"manifest.json")==row["manifest_sha256"] and sha(p/"timing.json")==row["timing_sha256"]
        model,length,strategy,precision,repeat=key
        hs=inputs.setdefault((model,length),row["input_sha256"])
        assert hs==row["input_sha256"], (model,length,"input mismatch")
        t=read(p/"timing.json")
        before,after=t["selection_before"],t["selection_after"]
        data[key]=dict(model=model, context=length, batch=BATCH, strategy=strategy, precision=precision, repeat=repeat,
                       origin=row["origin"], tok_s=t["committed"]/t["seconds"], committed=t["committed"],
                       seconds=t["seconds"], ms_per_round=1000*t["seconds"]/STEPS,
                       tokens_per_request_round=t["committed"]/(STEPS*BATCH),
                       timed_refreshes=after["refreshes"]-before["refreshes"] if after is not None else 0,
                       peak_reserved_gib=t["peak_reserved_bytes"]/2**30, receipt=row["receipt"])
    if data:
        with (out/"timing.csv").open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(next(iter(data.values()))))
            writer.writeheader()
            writer.writerows(data.values())
    points,pairs=[],[]
    for (length,model),(strategy,precision) in product(GROUPS,ARMS):
        ts=[data[model,length,strategy,precision,r] for r in REPEATS if (model,length,strategy,precision,r) in data]
        points.append(dict(model=model,context=length,strategy=strategy,precision=precision,repeats=len(ts),
                           tok_s=median(g["tok_s"] for g in ts) if ts else None,
                           origins=sorted({g["origin"] for g in ts})))
    for (length,model),strategy,repeat in product(GROUPS,"ABF",REPEATS):
        fp,lq=(data.get((model,length,strategy,p,repeat)) for p in ("fp","lq"))
        if fp and lq and fp["origin"]==lq["origin"]:
            pairs.append(dict(model=model,context=length,strategy=strategy,repeat=repeat,origin=fp["origin"],
                              fp_tok_s=fp["tok_s"],lq_tok_s=lq["tok_s"],lq_over_fp=lq["tok_s"]/fp["tok_s"]))
    (out/"paired.jsonl").write_text("".join(json.dumps(r)+"\n" for r in pairs))
    save(out/"summary.json",dict(expected=72,accepted=len(data),
         reused=sum(r["origin"]=="verified_reuse" for r in data.values()),points=points, paired_rounds=len(pairs),
         failures=[r for r in rows.values() if r["status"]!="accepted"]))
    return len(data)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--base",type=Path,default=checks.BASE)
    parser.add_argument("--reuse",type=Path)
    parser.add_argument("--retry-failed",action="store_true")
    parser.add_argument("--report",action="store_true")
    args=parser.parse_args()
    out=args.out
    journal=out/"index.jsonl"
    rows={} if not journal.exists() else {checks.key_for(row):row for row in map(json.loads,journal.read_text().splitlines())}
    if args.report:
        summarize(out,rows)
        return
    if args.reuse is not None:
        try:
            reuse_gdn_f(out,args.reuse,args.base,rows,journal)
        except (AssertionError, KeyError, OSError, ValueError) as e:
            print("GDN F reuse rejected",repr(e),flush=True)
    summarize(out,rows)
    qualification={}
    for precision in ("fp","lq"):
        try:
            qualification[precision]=qualify_kda(out,args.base,precision)
        except (AssertionError, KeyError, OSError, RuntimeError, ValueError) as e:
            print("QUALIFICATION_FAILED",precision,repr(e),flush=True)
    save(out/"qualification.json",qualification)
    for repeat in REPEATS:
        for length,model in GROUPS:
            for strategy,precision in checks.ORDERS[repeat-1]:
                if (model,strategy)==("kda","F") and precision not in qualification:
                    continue
                key=model,length,strategy,precision,repeat
                if key in rows and (rows[key]["status"]=="accepted" or not args.retry_failed):
                    continue
                row=attempt(out,args.base,key)
                rows[key]=row
                checks.append_receipt(journal,row)
                summarize(out,rows)
    if summarize(out,rows)!=72:
        raise SystemExit("Incomplete batch-128 matrix, see index and driver log")


if __name__=="__main__":
    main()
