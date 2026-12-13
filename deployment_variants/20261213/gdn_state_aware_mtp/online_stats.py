"""Aggregate real stream throughput and separately measured GPU stage costs."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
from pathlib import Path
from random import Random
from statistics import median

from plan import write
from prepare import file_hash, ids_hash, read


def mean(seq):
    return sum(seq)/len(seq)


def sample_pairs(rows):
    by_prompt=defaultdict(list)
    for r in rows:
        by_prompt[r["key"]].append(r)
    keys=sorted(by_prompt)
    rng=Random(20261213)
    def relative(sample):
        a=sum(x["candidate_tokens"] for x in sample)/sum(x["candidate_seconds"] for x in sample)
        b=sum(x["fixed_tokens"] for x in sample)/sum(x["fixed_seconds"] for x in sample)
        return a/b
    draws=sorted(relative([r for key in rng.choices(keys,k=len(keys)) for r in by_prompt[key]])
                 for _ in range(800))
    return dict(n=len(rows),prompts=len(keys),relative=relative(rows),
                lo=draws[19],hi=draws[779],equal=sum(r["output_equal"] for r in rows))


def summarize(root,out):
    per_request = []
    measured = defaultdict(list)
    stage_times = defaultdict(lambda:defaultdict(list))
    continuations = {}
    bad=[]
    source=root/"results"
    for directory in sorted(source.iterdir()):
        receipt = root/"ops"/f"{directory.name}.exit"
        if not receipt.exists():
            continue
        exitcode=int(receipt.read_text())
        if exitcode or not (directory/"complete.json").exists():
            bad.append(dict(run=directory.name,exit=exitcode))
            continue
        manifest=read(directory/"manifest.json")
        if manifest["method"]=="switch-check":
            continue
        physical=read(directory/"physical.json")
        assert physical["periodic_replay"] and physical["ring_length"]==16 and not physical["snapshot"]
        assert physical["buffers"]["temporal"]["dtype"]=="torch.float32"
        assert physical["state_kv_dtype"]=="torch.bfloat16"
        paths=sorted((directory/"requests").glob("*.json"))
        assert len(paths)==read(directory/"complete.json")["prompts"]==(2 if manifest["diagnostic"] else 32)
        memory=read(directory/"memory.json")["peak_mib"]
        for p in paths:
            request=read(p)
            assert request["output_sha256"]==ids_hash(request["ids"])
            assert request["output_tokens"]==len(request["ids"])
            rid=f"state-online:{request['group']}:{request['key']}:{request['repeat']}"
            path=directory/"rounds"/f"{rid}.json"
            assert request["raw_rounds"]==file_hash(path)
            rows=read(path)
            assert len(rows)==request["rounds"] and sum(x["after"]-x["before"] for x in rows)==request["output_tokens"]-1
            assert all(r["width"]==r["k"]+1 and r["proposal_model_calls"]==r["k"]-1 for r in rows)
            assert all(r["accepted"]<=r["k"] and r["after"]-r["before"]<=r["accepted"]+1 for r in rows)
            if manifest["diagnostic"]:
                for row in rows:
                    for stage,val in row["gpu_ms"].items():
                        stage_times[request["method"],request["group"]][stage].append(val)
                continue
            key=request["method"],request["key"],request["repeat"]
            assert key not in continuations
            continuations[key]=request["ids"]
            row=dict(
                **{k:v for k,v in request.items() if k not in {"ids","stop","torch_allocator"}},
                stop=request["stop"]["type"],verify_tokens=sum(r["width"] for r in rows),
                proposed_measured=sum(r["k"] for r in rows),accepted_measured=sum(r["accepted"] for r in rows),
                committed_measured=sum(r["after"]-r["before"] for r in rows),
                wall_ms=sum(r["wall_ns"] for r in rows)/1e6,
                decision_ms=sum(r["decision_ns"] for r in rows)/1e6,
                target_graph_rounds=sum("target" in r["graphs"] for r in rows),
                proposal_graph_rounds=sum("draft" in r["graphs"] for r in rows),
                extend_graph_rounds=sum("extend" in r["graphs"] for r in rows),
                switches=sum(r["switched"] for r in rows),peak_device_mib=memory,
                peak_torch_mib=request["torch_allocator"][0]/(1024*1024),
                k_counts=dict(Counter(r["k"] for r in rows)),
            )
            per_request.append(row)
            measured[row["method"],row["group"]].append(row)
    result=[]
    for (method,g),rows in sorted(measured.items()):
        nr=sum(r["rounds"] for r in rows)
        count=sum(r["decode_tokens"] for r in rows)
        costs=sum(r["decode_seconds"] for r in rows)
        counts=Counter()
        for r in rows:
            counts.update(r["k_counts"])
        again=[]
        for rep in sorted(set(r["repeat"] for r in rows)):
            s=[r for r in rows if r["repeat"]==rep]
            again.append(dict(repeat=rep,n=len(s),
                              tok_s=sum(r["decode_tokens"] for r in s)/sum(r["decode_seconds"] for r in s)))
        hashes=defaultdict(list)
        for r in rows:
            hashes[r["key"]].append(r["output_sha256"])
        repeated=[v for v in hashes.values() if len(v)>1]
        result.append(dict(
            method=method,group=g,n=len(rows),prompts=len(set(r["key"] for r in rows)),
            tok_s=count/costs,decode_tokens=count,decode_seconds=costs,
            total_tok_s=sum(r["output_tokens"] for r in rows)/sum(r["seconds"] for r in rows),
            ttft=median(r["ttft"] for r in rows),e2e=median(r["seconds"] for r in rows),
            output_mean=mean([r["output_tokens"] for r in rows]),
            stop=dict(Counter(r["stop"] for r in rows)),rounds=nr,
            mean_draft=sum(r["proposed_measured"] for r in rows)/nr,
            mean_accepted=sum(r["accepted_measured"] for r in rows)/nr,
            mean_committed=sum(r["committed_measured"] for r in rows)/nr,
            wall_ms=sum(r["wall_ms"] for r in rows)/nr,
            decision_ms=sum(r["decision_ms"] for r in rows)/nr,
            gpu_ms={k:mean(v) for k,v in stage_times[method,g].items()},
            switches=sum(r["switches"] for r in rows),
            graph={k:sum(r[f"{k}_graph_rounds"] for r in rows)/nr for k in ("proposal","target","extend")},
            depth_fraction={k:v/nr for k,v in sorted(counts.items())},
            peak_device_mib=max((r["peak_device_mib"] for r in rows if r["peak_device_mib"] is not None),default=None),
            peak_torch_mib=max(r["peak_torch_mib"] for r in rows),repeats=again,
            repeated_output_equal=sum(len(set(v))==1 for v in repeated),repeated_output_total=len(repeated),
        ))
    pair=[]
    for method,g in sorted(measured):
        if method=="fixed5" or ("fixed5",g) not in measured:
            continue
        base={(r["key"],r["repeat"]):r for r in measured["fixed5",g]}
        for row in measured[method,g]:
            key=(row["key"],row["repeat"])
            if key not in base or not row["decode_tokens"] or not base[key]["decode_tokens"]:
                continue
            other=base[key]
            assert row["input_sha256"]==other["input_sha256"]
            prompt,repeat=key
            tokens=continuations[method,prompt,repeat]
            reference=continuations["fixed5",prompt,repeat]
            fork=next((i for i,(x,y) in enumerate(zip(tokens,reference),1) if x!=y),None)
            if fork is None and len(tokens)!=len(reference):
                fork=min(len(tokens),len(reference))+1
            assert (fork is None)==(row["output_sha256"]==other["output_sha256"])
            pair.append(dict(group=g,method=method,key=row["key"],repeat=row["repeat"],
                         ratio=(row["decode_tokens"]/row["decode_seconds"])/(other["decode_tokens"]/other["decode_seconds"]),
                         output_equal=row["output_sha256"]==other["output_sha256"],
                         output_delta=row["output_tokens"]-other["output_tokens"],
                         first_fork=fork,ttft_delta=row["ttft"]-other["ttft"],
                         e2e_ratio=row["seconds"]/other["seconds"],
                         candidate_tokens=row["decode_tokens"],candidate_seconds=row["decode_seconds"],
                         fixed_tokens=other["decode_tokens"],fixed_seconds=other["decode_seconds"]))
    relative=[]
    for method,g in sorted({(r["method"],r["group"]) for r in pair}):
        matched=[r for r in pair if r["group"]==g and r["method"]==method]
        identical=[r for r in matched if r["output_equal"]]
        relative.append(dict(group=g,method=method,all=sample_pairs(matched),
                             output_equal=sample_pairs(identical) if identical else None))
    out.mkdir(exist_ok=True)
    write(out/"online.json",dict(results=result,missing=bad,paired=pair,paired_throughput=relative))
    if per_request:
        with (out/"online_requests.csv").open("w",newline="") as f:
            w=csv.DictWriter(f,list(per_request[0]))
            w.writeheader()
            w.writerows(per_request)
    if pair:
        with (out/"online_pairs.csv").open("w",newline="") as f:
            w=csv.DictWriter(f,list(pair[0]))
            w.writeheader()
            w.writerows(pair)
    print("ONLINE_REDUCED",len(per_request),len(bad),flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    summarize(a.root,a.out)
