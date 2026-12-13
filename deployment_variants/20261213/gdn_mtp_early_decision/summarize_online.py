"""Validate online traces and compute same-prompt, same-repeat speed ratios."""

from argparse import ArgumentParser
from collections import defaultdict
import csv
from pathlib import Path

import numpy as np

from online_early import FORMAL, FIXED
from plan import write
from policy_early import GROUPS
from prepare import file_hash, ids_hash, read
from statistics_early import cluster, interval, pack


METHODS = ("ar", *FORMAL)
DYNAMIC = ("hibana","svip","svip-opt","dloop")


def fork(left,right):
    j=next((i for i,(a,b) in enumerate(zip(left,right),1) if a!=b),None)
    return j if j is not None else (min(len(left),len(right))+1 if len(left)!=len(right) else None)


def registry(root):
    run = root/"results"
    cfg=root/"fit"/"decision.json"
    expected=read(root/"new-test.json")
    cases={p["key"]:p for p in expected["prompts"]}
    assert len(cases)==128 and file_hash(root/"new-test.json")==read(cfg)["test_plan_sha256"]
    coefficients={}
    instances={}
    data={}
    for path in sorted(run.glob("*-r[012]")):
        manifest=path/"manifest.json"
        if not manifest.exists():
            continue
        m=read(manifest)
        assert m["cap"]==4096 and m["natural_stop"] and m["seed"]==1
        assert m["gpu_uuid"]==expected["archived_manifest"]["gpu_uuid"]
        assert m["controller"]==file_hash(path/"controller.json")==file_hash(cfg)
        assert m["suite"] in ("ar","online")
        assert all(c["input_sha256"]==cases[c["key"]]["input_sha256"] for c in m["cases"])
        coefficients[path.name]=m["code_sha256"]
        instances[path.name]=dict(manifest=file_hash(manifest),cases=len(m["cases"]),
            suite=m["suite"],methods=m["methods"],repeats=m["repeats"],
            completed=(path/"complete.json").exists())
        for file in path.glob("requests/*.json"):
            row=read(file)
            prompt=cases[row["key"]]
            assert row["input_sha256"]==prompt["input_sha256"]
            assert row["input_tokens"]==prompt["prompt_tokens"] and row["group"]==prompt["group"]
            assert row["method"] in m["methods"] and row["repeat"] in m["repeats"]
            assert ids_hash(row["ids"])==row["output_sha256"] and len(row["ids"])==row["output_tokens"]
            assert row["finish"]["type"] in ("stop","length")
            assert row["finish"]["type"]!="length" or row["output_tokens"]==4096
            assert 0<row["ttft"]<=row["seconds"] and row["first_tokens"]>0
            assert row["decode_tokens"]==row["output_tokens"]-row["first_tokens"]
            row["panel"]=m["panel"]
            row["archive"]=path.name
            row["tpot_ms"]=1000*row["decode_seconds"]/row["decode_tokens"] if row["decode_tokens"] else None
            row["decode_tok_s"]=row["decode_tokens"]/row["decode_seconds"] if row["decode_tokens"] else None
            largest=row.get("torch_allocator")
            row["allocator_peak_gib"]=largest[0]/2**30 if largest else None
            key=(row["group"],row["key"],row["repeat"],row["method"])
            assert key not in data, key
            if row["method"]!="ar":
                raw=path/"rounds"/f'{row["rid"]}.json'
                assert file_hash(raw)==row["rounds_sha256"]
                sequence=read(raw)
                assert len(sequence)==row["rounds"] and row["rounds"]<=row["verify_count"]
                assert sum(s["k"] for s in sequence)==row["proposed"]
                assert sum(s["accepted"] for s in sequence)==row["accepted"]
                assert all(s["verify_width"]==s["k"]+1 and s["draft_graph_steps"]<=s["k"]-1 for s in sequence)
                assert not sequence or sequence[0]["before"]==1 and sequence[-1]["after"]==row["output_tokens"]
                assert all(a["after"]==b["before"] for a,b in zip(sequence,sequence[1:]))
                row["round_wall_s"]=sum(s["wall_ns"] for s in sequence)*1e-9
                row["round_tokens"]=sum(s["after"]-s["before"] for s in sequence)
                row["graph_rounds"]=sum(s["draft_graph_steps"]==s["k"]-1 for s in sequence)
                row["split_cpu_s"]=sum(s["switch_ns"] for s in sequence)*1e-9
                row["scalar_cpu_s"]=sum(s["sync_ns"] for s in sequence)*1e-9
                row["round_shape_sha256"]=ids_hash([s[k] for s in sequence for k in ("before","after","k","accepted")])
            data[key]=row
    return expected,cases,instances,coefficients,data


def positive_sum(rows,key):
    return sum(r.get(key,0) or 0 for r in rows)


def aggregate(rows):
    if not rows:
        return {}
    v=[r for r in rows if r["decode_tokens"]]
    keys=np.asarray([r["key"] for r in rows])
    w,ix=cluster(keys)
    def arr(key):
        return np.array([float(r.get(key,0) or 0) for r in rows])
    def ratio(num,den,valid=None):
        x,z=arr(num),arr(den)
        if valid:
            mask=np.array([bool(r[valid]) for r in rows])
            x,z=x*mask,z*mask
        base=w@pack(x,ix,w.shape[1])
        denom=w@pack(z,ix,w.shape[1])
        with np.errstate(invalid="ignore",divide="ignore"):
            rate=base/denom
        band=interval(rate[1:]) if w.shape[1]>=5 else [None,None]
        return dict(value=float(rate[0]) if np.isfinite(rate[0]) else None,ci95=band)
    def mean(key):
        return float(np.mean([r[key] for r in rows]))
    spec=rows[0]["method"]!="ar"
    result=dict(requests=len(rows),prompts=len(set(keys)),valid_decode=len(v),output_tokens=positive_sum(rows,"output_tokens"),
                eos=sum(r["finish"]["type"]=="stop" for r in rows),ttft=mean("ttft"),elapsed=mean("seconds"),
                output_length=mean("output_tokens"),decode=ratio("decode_tokens","decode_seconds","decode_tokens"),
                end_to_end=ratio("output_tokens","seconds"),
                peak_gib=max((r["allocator_peak_gib"] for r in rows if r["allocator_peak_gib"] is not None),default=None))
    t=result["decode"]["value"]
    result["tpot_ms"]=1000/t if t else None
    if spec and positive_sum(rows,"rounds"):
        rounds=positive_sum(rows,"rounds")
        result.update(rounds=rounds,mean_k=positive_sum(rows,"proposed")/rounds,
                      accepted=positive_sum(rows,"accepted")/rounds,committed=positive_sum(rows,"round_tokens")/rounds,
                      round_ms=1000*positive_sum(rows,"round_wall_s")/rounds,
                      decisions=positive_sum(rows,"decisions")/rounds,
                      graph=positive_sum(rows,"graph_steps")/positive_sum(rows,"draft_steps"),
                      graph_rounds=positive_sum(rows,"graph_rounds")/rounds,
                      empty_terminal_rounds=positive_sum(rows,"non_emitting_rounds"))
    return result


def pairing(a,b):
    rows=[]
    for one,two in zip(a,b,strict=True):
        assert (one["group"],one["key"],one["repeat"],one["input_sha256"])==(
            two["group"],two["key"],two["repeat"],two["input_sha256"])
        divergence=fork(one["ids"],two["ids"])
        assert (divergence is None)==(one["output_sha256"]==two["output_sha256"])
        shape_one,shape_two=(r.get("round_shape_sha256") for r in (one,two))
        trial=dict(key=one["key"],group=one["group"],repeat=one["repeat"],candidate=one["method"],
                reference=two["method"],fork=divergence,same=divergence is None,
                same_round_shape=shape_one is not None and shape_one==shape_two,
                candidate_output=one["output_tokens"],reference_output=two["output_tokens"],
                candidate_stop=one["finish"]["type"],reference_stop=two["finish"]["type"],
                elapsed_ratio=one["seconds"]/two["seconds"],ttft_ratio=one["ttft"]/two["ttft"])
        if one["decode_tok_s"] is not None and two["decode_tok_s"] is not None:
            trial["ratio"]=one["decode_tok_s"]/two["decode_tok_s"]
        rows.append(trial)
    return rows


def paired_stat(a,b,details):
    final={}
    scopes={"all":lambda d:True,"same-output":lambda d:d["same"]}
    if details and details[0]["candidate"]=="svip-opt" and details[0]["reference"]=="svip":
        scopes["same-output-and-depth"]=lambda d:d["same"] and d["same_round_shape"]
    for title,eligible in scopes.items():
        rows=[(x,y,d) for x,y,d in zip(a,b,details,strict=True) if "ratio" in d and eligible(d)]
        if not rows:
            final[title]=dict(pairs=0,prompts=0)
            continue
        w,indices=cluster(np.array([d["key"] for _,_,d in rows]))
        def arr(j,key):
            return np.asarray([x[j][key] for x in rows])
        sa=(w@pack(arr(0,"decode_tokens"),indices,w.shape[1]))/(w@pack(arr(0,"decode_seconds"),indices,w.shape[1]))
        sb=(w@pack(arr(1,"decode_tokens"),indices,w.shape[1]))/(w@pack(arr(1,"decode_seconds"),indices,w.shape[1]))
        by_prompt=defaultdict(list)
        for _,_,d in rows:
            by_prompt[d["key"]].append(d["ratio"])
        medians=[np.median(by_prompt[key]) for key in sorted(by_prompt)]
        elapsed=arr(2,"elapsed_ratio")
        band=interval(sa[1:]/sb[1:]) if w.shape[1]>=5 else [None,None]
        final[title]=dict(pairs=len(rows),prompts=w.shape[1],total_ratio=float(sa[0]/sb[0]),
                          total_ratio_ci95=band,prompt_median=float(np.median(medians)),
                          range=[float(np.min(arr(2,"ratio"))),float(np.max(arr(2,"ratio")))],
                          individual_ratio_median=float(np.median(arr(2,"ratio"))),
                          elapsed_median=float(np.median(elapsed)),
                          length_delta=float(np.mean(arr(2,"candidate_output")-arr(2,"reference_output"))))
    return final


def compare(data,group,expected_keys):
    mapping={m:{(key,rep):val for (g,key,rep,method),val in data.items()
                if g==group and m==method and key in expected_keys} for m in METHODS}
    methods={m:aggregate(list(rows.values())) for m,rows in mapping.items()}
    def best(names):
        measured=[m for m in names if methods[m].get("decode",{}).get("value") is not None]
        if not measured:
            return None
        largest=max(methods[m]["requests"] for m in measured)
        return max((m for m in measured if methods[m]["requests"]==largest),key=lambda m:methods[m]["decode"]["value"])
    fixed,dynamic=best(FIXED),best(DYNAMIC)
    details=[]
    for m in METHODS:
        comparators=[("fixed",fixed),("dynamic",dynamic),("ar","ar")]
        if m in ("single","uncertain","utility"):
            comparators.extend((base,base) for base in ("interval","hibana","svip-opt","dloop"))
        elif m=="svip-opt":
            comparators.append(("svip","svip"))
        for caption,ref in comparators:
            if ref is None or not mapping[m] or not mapping[ref]:
                continue
            keys=sorted(mapping[m].keys()&mapping[ref].keys())
            a=[mapping[m][key] for key in keys]
            b=[mapping[ref][key] for key in keys]
            pairs=pairing(a,b)
            details.extend(dict(comparator=caption,**row) for row in pairs)
            methods[m].setdefault("paired",{})[caption]=paired_stat(a,b,pairs)
    return dict(methods=methods,fixed=fixed,dynamic=dynamic,planned_per_method=3*len(expected_keys)),details


def wide_probe(root,cases):
    stage=root/"results"/"wide-dloop"
    if not (stage/"complete.json").exists():
        return {}
    meta=read(stage/"manifest.json")
    assert meta["ring"]==32 and meta["cap"]==4096
    arms=defaultdict(dict)
    for file in sorted((stage/"requests").glob("*.json")):
        row=read(file)
        key=row["key"]
        assert row["input_sha256"]==cases[key]["input_sha256"]
        assert row["input_tokens"]==cases[key]["prompt_tokens"] and cases[key]["index"]<8
        assert ids_hash(row["ids"])==row["output_sha256"] and len(row["ids"])==row["output_tokens"]
        raw=stage/"rounds"/f'{row["rid"]}.json'
        assert file_hash(raw)==row["rounds_sha256"]
        seq=read(raw)
        assert all(r["k"] in (3,6,9,12) for r in seq)
        row["decode_tok_s"]=row["decode_tokens"]/row["decode_seconds"] if row["decode_tokens"] else None
        row.update(round_wall_s=sum(r["wall_ns"] for r in seq)*1e-9,
                   round_tokens=sum(r["after"]-r["before"] for r in seq),
                   graph_rounds=sum(r["draft_graph_steps"]==r["k"]-1 for r in seq),
                   allocator_peak_gib=row["torch_allocator"][0]/2**30)
        arms[row["group"],row["method"]][key,row["repeat"]]=row
    groups={}
    for g in GROUPS:
        names=meta["methods"]
        group={}
        left=arms[g,"dloop-wide"]
        assert len(left)==24
        for method in names:
            other=arms[g,method]
            assert other.keys()==left.keys()
            keys=sorted(left)
            a,b=[left[k] for k in keys],[other[k] for k in keys]
            group[method]=dict(absolute=aggregate(b),paired=paired_stat(a,b,pairing(a,b)))
        groups[g]=group
    return dict(ring=32,planned=240,comparison="dloop-wide / listed arm",groups=groups)


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--complete",action="store_true")
    args=parser.parse_args()
    root=args.root
    _,cases,instances,versions,data=registry(root)
    out=root/"analysis"
    out.mkdir(exist_ok=True)
    table={}
    pair_details=[]
    for panel in ("primary","confirmation","combined"):
        table[panel]={}
        for group in GROUPS:
            keys={key for key,item in cases.items() if item["group"]==group and
                  (panel=="combined" or (panel=="primary")==item["online_priority"])}
            table[panel][group],details=compare(data,group,keys)
            pair_details.extend(dict(panel=panel,**r) for r in details)
    expected={(item["group"],key,rep,m) for key,item in cases.items() for rep in range(3) for m in METHODS}
    absent=sorted(expected-set(data))
    write(out/"online-results.json",dict(passed=not absent,planned=len(expected),completed=len(data),
                    missing=absent,code_versions=versions,stages=instances,table=table,
                    wide_probe=wide_probe(root,cases)))
    cols=("panel","group","key","repeat","method","input_sha256","output_sha256","output_tokens",
          "decode_tok_s","ttft","tpot_ms","seconds","finish","rounds","proposed","accepted","decisions",
          "graph_steps","draft_steps","allocator_peak_gib","archive")
    with (out/"timing.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,cols,extrasaction="ignore")
        writer.writeheader()
        writer.writerows({**r,"finish":r["finish"]["type"]} for _,r in sorted(data.items()))
    if pair_details:
        cols=sorted(set().union(*(r.keys() for r in pair_details)))
        with (out/"online-paired.csv").open("w",newline="") as f:
            writer=csv.DictWriter(f,cols)
            writer.writeheader()
            writer.writerows(pair_details)
    if args.complete:
        assert not absent, (len(absent),"online rows still missing")
    print("EARLY_ONLINE_SUMMARY",len(data),"/",len(expected),flush=True)


if __name__=="__main__":
    main()
