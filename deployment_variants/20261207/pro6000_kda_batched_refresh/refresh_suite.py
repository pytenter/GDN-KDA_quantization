"""Qualify and pair serial and batch refresh against full-history B."""

import argparse
from collections import defaultdict
import csv
from importlib.util import module_from_spec, spec_from_file_location
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import mean, median
import subprocess
import sys
import time

from batch_case import HERE, read, source_hashes, validate
from paired import MATCH, batch64, references, run_one, save, success, verify_case


stage0_spec = spec_from_file_location("sampled_stage0_suite", HERE.parent / "pro6000_kda_stage0_profile/suite.py")
stage0_suite = module_from_spec(stage0_spec)
stage0_spec.loader.exec_module(stage0_suite)


ARMS = ("full_b", "serial_f", "batched_f")
LENGTHS = (4096, 8192)


def output(replay):
    tokens = defaultdict(list)
    for frame in replay["warm_frames"] + replay["rounds"]:
        for rid, delta in frame.items():
            tokens[rid].extend(delta)
    return dict(tokens)


def compare_replays(a, b):
    at, bt = map(output, (a,b))
    assert at.keys() == bt.keys()
    scope = {}
    for rid in at:
        left, right = at[rid], bt[rid]
        mismatched = next((i for i,(x,y) in enumerate(zip(left,right)) if x != y), None)
        scope[rid] = dict(device_tokens=len(left), serial_tokens=len(right), first_differing_token=mismatched)
    af, bf = (r["warm_frames"] + r["rounds"] for r in (a,b))
    first = next((i for i,(x,y) in enumerate(zip(af,bf)) if x!=y), None)
    generated = ([max(map(len,output(dict(warm_frames=[],rounds=r[:first+1])).values()))
                  for r in (af,bf)] if first is not None else None)
    return dict(exact_warm_rounds=a["warm_frames"] == b["warm_frames"], exact_commit_rounds=a["rounds"] == b["rounds"],
                exact_acceptance_rounds=a["acceptance"] == b["acceptance"],
                first_acceptance_delta=next((i for i,(x,y) in enumerate(zip(a["acceptance"],b["acceptance"])) if x!=y), None),
                identical_final_requests=sum(at[rid] == bt[rid] for rid in at),
                exact_token_prefix_requests=sum(x["first_differing_token"] is None for x in scope.values()),
                first_free_running_difference=first, max_generated_at_first_difference=generated,
                difference_before_first_possible_refresh=generated is not None and max(generated)<128,
                requests=scope)


def qualification(root, fixture, previous_proof, shadow_root, refs):
    cases = []
    files = {str(fixture): batch64.sha(fixture)}
    fixture_rows = read(fixture)
    assert len(fixture_rows) == 8 and all(row["exact"] == len(row["active_rows"]) for row in fixture_rows)
    fixed = []
    for length in LENGTHS:
        for batch in (2,64):
            a,b = (root/f"{length}-b{batch}-{arm}" for arm in ("batched","serial"))
            for p in (a,b):
                success(p)
                config = read(p/"manifest.json")
                assert list(config["inputs"].items()) == list(refs[length][0]["inputs"].items())[:batch]
                assert config["refresh_variant"]["hashes"] == source_hashes()
                assert config["refresh_variant"]["mode"] == "check"
                for name in ("manifest.json", "replay.json", "timing.json", "exit.json"):
                    files[str(p/name)] = batch64.sha(p/name)
            validate(a,batch,True)
            stats = read(a/"batched_refresh.json")
            shadow = read(a/"rank_shadow.json")
            assert stats["shadow_exact"] == shadow["sampled"] and not shadow["mismatches"]
            assert stats["shadow_exact"] == sum(len(r["rows"]) for r in shadow["verified"])
            for name in ("rank_shadow.json", "batched_refresh.json", "state_path.json", "target_mla_graph.json"):
                files[str(a/name)] = batch64.sha(a/name)
            comparison = compare_replays(read(a/"replay.json"), read(b/"replay.json"))
            cases.append(dict(context=length, batch=batch, exact_refreshes=stats["shadow_exact"], **comparison))
        p=shadow_root/str(length)
        success(p)
        same=read(p/"same_input.json")
        assert same["length"]==length and same["batch"]==64 and len(same["validated"])==6 and len(same["stages"])==18
        assert all(x["requests"]==64 and x["selected_drafts_exact"] and x["accepted_lengths_exact"]
                   and x["committed_token_ids_exact"] for x in same["validated"])
        assert all(x["physical_slots_exact"] and x["kv_writes_exact"] and x["logits_exact"] for x in same["stages"])
        validate(p,64,True)
        assert list(read(p/"manifest.json")["inputs"].items())==list(refs[length][0]["inputs"].items())
        for name in ("same_input.json","manifest.json","batched_refresh.json","exit.json"):
            files[str(p/name)]=batch64.sha(p/name)
        fixed.append(dict(context=length, exact_draft_stages=18, exact_target_verification_requests=6*64))
    previous = read(previous_proof)
    assert previous["model"] == "Ling-3.0-tiny" and previous["graph_replay"]
    assert all(r["all_candidate_and_resumed_state_bits_exact"] for r in previous["trials"])
    files[str(previous_proof)] = batch64.sha(previous_proof)
    return dict(files=files, paired_checks=cases, same_input_verification=fixed)


def verify_new(row, out, reference):
    if row["arm"] == "full_b":
        return verify_case(row, out, reference)
    if row["arm"] == "serial_f":
        return stage0_suite.verify(dict(row, arm="sampled_f"), out, reference)
    p, log = (out / row[field] for field in ("receipt", "log"))
    success(p)
    manifest, timing = (read(p/name) for name in ("manifest.json", "timing.json"))
    assert (manifest["context"], manifest["strategy"], manifest["repeat"]) == (row["context"], "F", row["repeat"])
    assert manifest["refresh_variant"] == dict(arm="batched", mode="formal", hashes=source_hashes())
    assert all(manifest[name] == reference[name] for name in MATCH)
    assert list(manifest["inputs"]) == list(reference["inputs"])
    validate(p,64,False)
    assert not manifest["diagnostic"] and isfinite(timing["seconds"]) and timing["seconds"] > 0
    assert set(timing["outputs"]) == set(reference["inputs"])
    assert sum(timing["per_round"]) == timing["committed"] == sum(r["count"] for r in timing["outputs"].values())
    assert isclose(timing["tok_s"], timing["committed"]/timing["seconds"], rel_tol=1e-12)
    lines = log.read_text(errors="replace").splitlines()
    start, = [i for i,line in enumerate(lines) if line == "CLOCK_START"]
    end, = [i for i,line in enumerate(lines) if line.startswith("DONE ")]
    assert start < end and not any("JIT compilation" in line or "Autotuning kernel" in line for line in lines[start+1:end])
    return {name:batch64.sha(p/name) for name in ("manifest.json", "timing.json", "state_path.json",
                                                 "target_mla_graph.json", "batched_refresh.json")}


def run_batched(out, length, repeat, base, ref):
    p = out/"cases"/f"kda-{length}-b64-batched-f-r{repeat}"/str(time.time_ns())
    p.parent.mkdir(parents=True, exist_ok=True)
    log = p.with_suffix(".log")
    cmd = [sys.executable, "-B", "-u", str(HERE/"batch_case.py"), "--arm", "batched", "--mode", "formal",
           "--length", str(length), "--batch", "64", "--repeat", str(repeat), "--base", str(base), "--out", str(p)]
    print("START", length, "batched_f", repeat, flush=True)
    with log.open("x") as stream:
        rc = subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT, check=False).returncode
    p.mkdir(exist_ok=True)
    save(p/"exit.json",dict(returncode=rc, argv=cmd))
    row = dict(context=length, arm="batched_f",repeat=repeat, status="accepted", returncode=rc,
               receipt=str(p.relative_to(out)), log=str(log.relative_to(out)))
    try:
        row["files"] = verify_new(row,out,ref)
    except (AssertionError,OSError,ValueError,KeyError) as exc:
        row.update(status="failed", detail=repr(exc), tail=log.read_text(errors="replace").splitlines()[-12:])
    print(row["status"].upper(), length, "batched_f",repeat,row.get("detail",""),flush=True)
    return row


def summarize(out, rows):
    data, pairs = {}, []
    for key, row in sorted(rows.items()):
        if row["status"] != "accepted":
            continue
        path = out/row["receipt"]
        assert all(batch64.sha(path/name)==digest for name,digest in row["files"].items())
        timing=read(path/"timing.json")
        a,b = timing["selection_before"], timing["selection_after"]
        data[key]=dict(context=key[0],arm=key[1],repeat=key[2],receipt=row["receipt"],seconds=timing["seconds"],
                       tok_s=timing["tok_s"],committed=timing["committed"],ms_per_round=timing["seconds"]*1000/64,
                       commits_per_req_turn=timing["committed"]/(64*64),refreshes=(b["refreshes"]-a["refreshes"] if a else 0))
    for n in LENGTHS:
        for repeat in (1,2,3):
            for kind in ("full_b","serial_f"):
                a,b = (n,"batched_f",repeat),(n,kind,repeat)
                if a not in data or b not in data:
                    continue
                x,y = data[a],data[b]
                p,q = (read(out/r["receipt"]/"timing.json")["outputs"] for r in (x,y))
                pairs.append(dict(context=n,repeat=repeat,baseline=kind,ratio=x["tok_s"]/y["tok_s"],
                                  ms_saved=y["ms_per_round"]-x["ms_per_round"],
                                  delta_commit=x["commits_per_req_turn"]-y["commits_per_req_turn"],
                                  same_timed_output_segments=sum(v==q[k] for k,v in p.items())))
    if data:
        with (out/"timing.csv").open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(next(iter(data.values()))))
            writer.writeheader()
            writer.writerows(data.values())
    (out/"paired.jsonl").write_text("".join(json.dumps(row)+"\n" for row in pairs))
    arms, paired = [], []
    for n in LENGTHS:
        for arm in ARMS:
            used=[row for (length,a,_),row in data.items() if (length,a)==(n,arm)]
            if used:
                arms.append(dict(context=n,arm=arm,n=len(used),**{field:median(r[field] for r in used) for field in
                            ("tok_s","ms_per_round","commits_per_req_turn","refreshes")}))
        for arm in ("full_b","serial_f"):
            used=[row for row in pairs if (row["context"],row["baseline"])==(n,arm)]
            if used:
                ratios=[row["ratio"] for row in used]
                paired.append(dict(context=n,baseline=arm,n=len(used),median=median(ratios),ratios=ratios,
                                   ms_saved=median(r["ms_saved"] for r in used),delta_commit=median(r["delta_commit"] for r in used)))
    save(out/"summary.json",dict(accepted=len(data),planned=18,arms=arms,paired=paired))


def profiles(root,out):
    ret=[]
    for length in LENGTHS:
        for arm in ("serial","batched"):
            p=root/f"{length}-{arm}"
            success(p)
            raw=read(p/"timing.json")
            profile=read(p/"refresh_profile.json")
            assert profile["arm"]==arm and profile["length"]==length and profile["batch"]==64
            assert raw["active_rows"]==[[64,256,64]] and raw["graph_replays_per_round"]==[4]*64
            q=raw["selection_after"]["refreshes"]-raw["selection_before"]["refreshes"]
            ret.append(dict(context=length,arm=arm,refreshes=q,mean_gpu_ms=mean(profile["gpu_ms"]),
                            mean_host_ms=mean(profile["host_ms"]),n=len(profile["gpu_ms"])))
    save(out/"refresh_breakdown.json",ret)


def key(row):
    return row["context"],row["arm"],row["repeat"]


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out",type=Path)
    cli.add_argument("phase",choices=("validate","profiles","formal","report"))
    for name in ("base","prior","proof","fixture","w16","profiles","shadow"):
        cli.add_argument("--"+name,type=Path)
    cli.add_argument("--retry-failed",action="store_true")
    args=cli.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    index=args.out/"index.jsonl"
    rows={} if not index.exists() else {key(r):r for r in map(json.loads,index.read_text().splitlines())}
    if args.phase=="profiles":
        profiles(args.profiles,args.out)
        return
    if args.phase=="report":
        summarize(args.out,rows)
        return
    refs=references(args.prior)
    qualified=qualification(args.proof,args.fixture,args.w16,args.shadow,refs)
    save(args.out/"qualification.json",qualified)
    if args.phase=="validate":
        return
    assert all((x["exact_warm_rounds"] and x["exact_commit_rounds"] and x["exact_acceptance_rounds"])
               or x["difference_before_first_possible_refresh"] for x in qualified["paired_checks"]), (
        "The free-running replay changed after refresh; inspect same-input and selection receipts")
    save(args.out/"manifest.json",dict(source_sha256=source_hashes(),arms=ARMS,batch=64,rounds=64,qualification=qualified,
         reference={n:dict(hash=refs[n][1],inputs=refs[n][0]["inputs"]) for n in LENGTHS}))
    for repeat in (1,2,3):
        for i,length in enumerate(LENGTHS):
            shift=(repeat-1+i)%3
            for arm in ARMS[shift:]+ARMS[:shift]:
                entry=(length,arm,repeat)
                ref=refs[length][0]
                previous=rows.get(entry)
                if previous and previous["status"]=="accepted":
                    assert verify_new(previous,args.out,ref)==previous["files"]
                    print("RESUME",*entry,flush=True)
                    continue
                if previous and not args.retry_failed:
                    raise RuntimeError(previous["log"])
                base=args.base or batch64.BASE
                if arm=="full_b":
                    r=run_one(args.out,length,arm,repeat,base,ref)
                elif arm=="serial_f":
                    r=stage0_suite.sampled_case(args.out,length,repeat,base,ref)
                    r["arm"]=arm
                else:
                    r=run_batched(args.out,length,repeat,base,ref)
                batch64.append_receipt(index,r)
                rows[entry]=r
                summarize(args.out,rows)
                if r["status"]!="accepted":
                    raise RuntimeError(r["log"])
    assert len(rows)==18 and all(r["status"]=="accepted" for r in rows.values())


if __name__=="__main__":
    main()
