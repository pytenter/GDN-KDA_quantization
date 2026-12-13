"""Matched depth and physical ring comparisons from authenticated GPU rounds."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from plan import write
from policy_early import GROUPS, check_cost
from prepare import file_hash, read
from statistics_early import cluster, interval, pack


def inventory(path):
    manifest=read(path/"manifest.json")
    qualification=read(path/"graphs.json")
    ring=manifest["ring"]
    depths=manifest["depths"]
    assert qualification["ring"]==ring and qualification["target_widths"]==[k+1 for k in depths]
    result={}
    drops=Counter()
    changes=Counter()
    cases=read(path/"plan.json")
    assert Counter(c["group"] for c in cases)=={g:6 for g in GROUPS}
    assert len({c["key"] for c in cases})==len(cases)
    assert read(path/"complete.json")["prompts"]==len(cases)
    for case in cases:
        key=case["key"]
        note=read(path/"receipts"/f"{key}.json")
        raw=path/"prefixes"/f"{key}.json"
        assert file_hash(raw)==note["prefix_sha256"]
        delta=path/"teacher-overrides"/f"{key}.json"
        assert file_hash(delta)==note["teacher_sha256"]
        changes[case["group"]]+=len(read(delta))
        observations=read(raw)
        assert [r["hash"] for r in observations]==[s["prefix_sha256"] for s in case["samples"]]
        for row in observations:
            group=case["group"]
            if "exclusion" in row:
                drops[group,row["exclusion"]]+=1
                continue
            series=[[r for r in row["rows"] if k==r["k"]] for k in depths]
            assert all(len(reps)==3 for reps in series)
            if any(len({(tuple(r["raw_output"]),tuple(r["candidates"])) for r in reps})>1 for reps in series):
                drops[group,"unstable-repeat"]+=1
                continue
            first=[reps[0] for reps in series]
            if any(a["candidates"]!=b["candidates"][:len(a["candidates"])] for a,b in zip(first,first[1:])):
                drops[group,"nonnested-draft"]+=1
                continue
            if any(r["raw_output"]!=r["reference_raw_output"] for allr in series for r in allr):
                drops[group,"reference-disagreement"]+=1
                continue
            value={k:dict(t=np.mean([r["wall_ns"]*1e-9 for r in arm]),
                          gpu_ms=np.mean([r["gpu_ms"] for r in arm]),
                          n=len(arm[0]["raw_output"]),a=arm[0]["accepted"],c=arm[0]["candidates"],
                          output=arm[0]["raw_output"]) for k,arm in zip(depths,series,strict=True)}
            assert all(v["t"]>0 and v["n"]==v["a"]+1 for v in value.values())
            assert all(x["n"]<=y["n"] for x,y in zip(list(value.values()),list(value.values())[1:]))
            assert row["hash"] not in result
            result[row["hash"]]=dict(group=group,key=key,position=row["position"],depths=value,p=row["draft_logp"])
    return result,dict(ring=ring,depths=depths,exclusions={g:{name:v for (x,name),v in drops.items() if g==x}
                 for g in GROUPS},teacher_changes=dict(changes),considered=len(result)+sum(drops.values()))


def rate(n,t,keys):
    a,b=np.asarray(n),np.asarray(t)
    w,c=cluster(np.asarray(keys))
    distribution=(w@pack(a,c,w.shape[1]))/(w@pack(b,c,w.shape[1]))
    return dict(tok_s=float(distribution[0]),ci95=interval(distribution[1:]))


def fixed(data,depth):
    if not data:
        return None
    rows=[p["depths"][depth] for p in data]
    res=rate([r["n"] for r in rows],[r["t"] for r in rows],[p["key"] for p in data])
    return dict(prefixes=len(rows),prompts=len({p["key"] for p in data}),k=depth,
                submit=float(np.mean([r["n"] for r in rows])),
                all_accept=float(np.mean([r["a"]==depth for r in rows])),
                gpu_ms=float(np.mean([r["gpu_ms"] for r in rows])),
                wall_ms=float(np.mean([r["t"] for r in rows])*1000),**res)


def depth_comparison(data,candidate,reference):
    w,indices=cluster(np.asarray([p["key"] for p in data]))
    rates=[]
    for depth in (candidate,reference):
        rows=[p["depths"][depth] for p in data]
        tokens=w@pack(np.asarray([r["n"] for r in rows]),indices,w.shape[1])
        times=w@pack(np.asarray([r["t"] for r in rows]),indices,w.shape[1])
        rates.append(tokens/times)
    delta=100*(rates[0]/rates[1]-1.)
    return dict(candidate=candidate,reference=reference,prefixes=len(data),prompts=w.shape[1],
                value=float(delta[0]),ci95=interval(delta[1:]) if w.shape[1]>=5 else [None,None])


def dloop(items,cfg,overhead):
    records=[]
    for row in items:
        k=3
        checks=0
        while k<12:
            checks+=1
            if sum(row["p"][k-3:k])<cfg["dloop"]:
                break
            k+=3
        chosen=row["depths"][k]
        added=checks*check_cost(overhead,[3])[0]+overhead["split"]
        records.append(dict(key=row["key"],position=row["position"],k=k,n=chosen["n"],checks=checks,
                            base_seconds=chosen["t"],estimated_extra_seconds=added))
    return dict(**rate([r["n"] for r in records],
                [r["base_seconds"]+r["estimated_extra_seconds"] for r in records],
                [r["key"] for r in records]),observations=records,scope="same-prefix cost model",extra_cost="W16 measured dispatch")


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    args=parser.parse_args()
    root=args.root
    records={}
    readout={}
    for ring in (16,32):
        stage=root/"results"/f"depth-{ring}"
        if (stage/"complete.json").exists():
            records[ring],readout[ring]=inventory(stage)
    tuning=read(root/"fit"/"decision.json")
    summary={}
    for g in GROUPS:
        tables={}
        for ring,data in records.items():
            table=[r for r in data.values() if r["group"]==g]
            tables[ring]={"fixed":[fixed(table,k) for k in readout[ring]["depths"]]}
            if ring==16:
                for label,f in (("reject-within-2",lambda y: y<2),("all-7",lambda y: y==7)):
                    sub=[r for r in table if f(r["depths"][7]["a"])]
                    tables[ring][label]=[fixed(sub,k) for k in (1,2,3,7)]
            if ring==32 and table:
                tables[ring]["dloop"]=dloop(table,tuning["groups"][g],tuning["overhead"][g])
                short=[r for r in tables[ring]["fixed"] if r["k"]<=7]
                wide=[r for r in tables[ring]["fixed"] if r["k"]>7]
                fastest=lambda rows:max(rows,key=lambda row:row["tok_s"])["k"]
                tables[ring]["best_wider_comparison"]=depth_comparison(table,fastest(wide),fastest(short))
        if set(records)=={16,32}:
            paired=[(records[16][p],records[32][p]) for p in sorted(records[16].keys()&records[32].keys())
                    if records[16][p]["group"]==g]
            tables["matched"]=[dict(k=k,prefixes=len(paired),
                same_candidates=sum(x["depths"][k]["c"]==y["depths"][k]["c"] for x,y in paired),
                same_output=sum(x["depths"][k]["output"]==y["depths"][k]["output"] for x,y in paired),
                w16=fixed([x for x,_ in paired],k),w32=fixed([y for _,y in paired],k)) for k in range(3,8)]
        summary[g]=tables
    write(root/"analysis"/"depth-results.json",dict(inventory=readout,by_length=summary))


if __name__=="__main__":
    main()
