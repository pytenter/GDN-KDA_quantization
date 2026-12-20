"""Audit 246 P2.7 starts, write blinded keys or score complete native runs.
Does not read private text or invoke inference. Supply the P2.7 results directory.
"""
import argparse, csv, hashlib, json
from pathlib import Path
from collections import defaultdict
import numpy as np

CHECK = dict(zip(["inputs","anchor_map","labels","T5_cost"],[
    "dc6cfb6c857ae3bef9f114e14f26d4d5b0c3adc4a82e0ee21546adaff28de2f5",
    "80ed4a9e7e149df43719c79492e65062acda7b977f24e8fdf9387354342867d4",
    "7042f1784fc7b8c8ad6f56d536f20f5caf47a46f0dade1a21f356350b9d842ea",
    "5be0255f9b004dde700668bbba66c7c42173554099c49f57c26d08e212f2222e"]))
ARMS = ("A","S1","R4")


def ensure(cond,msg):
    if not cond:
        raise ValueError(msg)


def read(p):
    with Path(p).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def ident(r):
    return r["key"],int(r["anchor"]),r["prefix_sha"]


def original(path):
    tables={}
    for name,h in CHECK.items():
        p=Path(path)/(name+".csv")
        ensure(hashlib.sha256(p.read_bytes()).hexdigest()==h,"Check original bytes of "+name+".csv")
        tables[name]=read(p)
    ins={r["key"]:r for r in tables["inputs"]}
    rows=[r for r in tables["anchor_map"] if r["oct"]==r["strict"]=="1"]
    panel={ident(r):r for r in rows}
    ensure(len(ins)==32 and len(rows)==len(panel)==len(set(i[2] for i in panel))==246,"Wrong panel")
    for (key,a,_),r in panel.items():
        ensure(int(r["context"])==int(ins[key]["ling_tokens"])+a-1 and int(r["remaining"])>16
               and r["aligned"]=="1" and r["clipped"]=="0","Bad anchor")
    A={}
    for r in tables["labels"]:
        i=ident(r)
        if i not in panel or r["k"]!="15":
            continue
        ensure(i not in A and r["chain_same"]=="1" and int(r["N"])==int(r["L"])+1,"Bad reference")
        A[i]=(int(r["L"]),r["candidate_sha"])
    ensure(A.keys()==panel.keys(),"Missing references")
    for r in tables["T5_cost"]:
        if r["anchors"]=="oct":
            k=int(r["k"])
            ls=[min(k,A[i][0]) for i in panel if panel[i]["cell"].split("-")[0]==r["length"]]
            ensure(abs(np.mean(ls)-float(r["L"]))<1e-10 and len(ls)==int(r["starts"]),"Cost mismatch")
    return panel,A


def load_scores(path,panel,A):
    all_runs={a:{} for a in ARMS}
    for r in read(path):
        i=ident(r)
        arm=r["arm"]
        ensure(arm in ARMS and i in panel and i not in all_runs[arm],"Unknown or duplicate row")
        val=int(r["L15"]), r["candidate_sha"]
        ensure(0<=val[0]<=15 and len(val[1])==64 and all(c in "0123456789abcdef" for c in val[1]),
               "Invalid candidate digest or count")
        ensure(arm!="A" or val==A[i],"Base reproduction failed")
        all_runs[arm][i]=val
    ensure(all(set(m)==set(panel) for m in all_runs.values()),"Need all 738 rows")
    return all_runs


def report(panel,scores):
    rnd=np.random.default_rng(446)
    report={}
    for band in ("8K","32K"):
        ids=sorted(i for i in panel if panel[i]["cell"].split("-")[0]==band)
        prompts=sorted({i[0] for i in ids})
        ensure((len(ids),len(prompts))=={"8K":(127,16),"32K":(119,15)}[band],"Coverage mismatch")
        masks=np.array([[i[0]==q for i in ids] for q in prompts],dtype=np.int64)
        strata=defaultdict(list)
        for j,q in enumerate(prompts):
            cells={panel[i]["cell"] for i in ids if i[0]==q}
            ensure(len(cells)==1,"Prompt crosses strata")
            strata[next(iter(cells))].append(j)
        weights=np.zeros((10000,len(prompts)),dtype=np.int64)
        for _,indexes in sorted(strata.items()):
            n=len(indexes)
            weights[:,indexes]=rnd.multinomial(n,[1/n]*n,size=len(weights))
        size=weights@masks.sum(1)
        summary=dict(starts=len(ids),questions=len(prompts),arms={},paired_L5={})
        lengths={}
        for arm,results in scores.items():
            L=np.array([results[i][0] for i in ids])
            surv=np.array([(L>=k).mean() for k in range(1,16)])
            lengths[arm]=np.minimum(L,5)
            metrics={f"L{k}":float(np.minimum(L,k).mean()) for k in [2,3,4,5,8,15]}
            ensure(abs(surv.sum()-metrics["L15"])<1e-10,"Invalid L15")
            metrics.update(survival=surv.tolist(),all15=int((L==15).sum()),
                           prompt_equal_L5=float(np.mean((masks@lengths[arm])/masks.sum(1))))
            summary["arms"][arm]=metrics
        if set(scores)==set(ARMS):
            for ref in ("A","S1"):
                delta=lengths["R4"]-lengths[ref]
                sums=masks@delta
                boot=weights@sums/size
                summary["paired_L5"]["R4-"+ref]=dict(delta=float(delta.mean()),
                    ci95=np.quantile(boot,[.025,.975]).tolist(),
                    simultaneous_4=np.quantile(boot,[.00625,.99375]).tolist(),
                    prompt_wtl=[int(v.sum()) for v in (sums>0,sums==0,sums<0)])
        report[band]=summary
    return report


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("p27",type=Path)
    ap.add_argument("--scores",type=Path)
    ap.add_argument("--keys",type=Path)
    args=ap.parse_args()
    panel,A=original(args.p27)
    if args.keys:
        with args.keys.open("x",newline="") as f:
            out=csv.writer(f)
            out.writerow(["key","anchor","prefix_sha","cell","context"])
            for i in sorted(panel):
                out.writerow([*i,panel[i]["cell"],panel[i]["context"]])
    scores=load_scores(args.scores,panel,A) if args.scores else {"A":A}
    print(json.dumps(report(panel,scores),indent=2))


if __name__=="__main__":
    main()
