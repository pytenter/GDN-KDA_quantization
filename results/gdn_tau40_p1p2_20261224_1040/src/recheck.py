"""Separate recomputation from packets and emitting rounds. Reads no private prompts."""
from __future__ import annotations
import argparse, collections, csv, gzip, json, math, os
from pathlib import Path
import numpy as np
from plan import put

def read(p):
    with p.open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))

def require(ok,msg):
    if not ok:
        raise ValueError(msg)

def recheck(d,phase):
    p=d/"public"
    raw=read(d/"gpu0.csv")+read(d/"gpu1.csv")
    byid={x["job_id"]:x for x in raw}
    n=3264 if phase=="P1" else 6144
    require(len(raw)==len(byid)==len({x["raw_sha"] for x in raw})==n,"count mismatch")
    for r,j in zip(raw,read(d/"jobs.csv"),strict=True):
        require(all(r[k]==v for k,v in j.items()),"plan mismatch")
    packets={}
    npack=nr=0
    with gzip.open(p/"packets.csv.gz","rt") as f:
        for r in csv.DictReader(f):
            ident=r["job_id"]
            count=int(r["n"])
            off=float(r["offset"])
            old,first,last=packets.get(ident,(0,off,0))
            require(ident in byid and old<count and off>=last and (old or count==1),"packet order")
            packets[ident]=(count,first,off)
            npack+=1
    rr=collections.defaultdict(collections.Counter)
    with gzip.open(p/"rounds.csv.gz","rt") as f:
        for r in csv.DictReader(f):
            ident=r["job_id"]
            count=rr[ident]
            a,b,k,l,width=map(int,[r["before"],r["after"],r["k"],r["accepted"],r["width"]])
            require(byid[ident]["method"]!="ar" and a==count["emitted"]+1 and
                    1<=b-a<=l+1<=width==k+1 and 1<=k<=15 and int(r["draft_steps"])==k-1
                    and r["graph"]=="1" and int(r["round"])==count["rounds"]+1,"broken round")
            count.update(emitted=b-a,proposed=k,accepted=l,rounds=1,decisions=len(r["decisions"].split()))
            count[k]+=1
            nr+=1
    require(set(packets)==set(byid),"incomplete streams")
    buckets=collections.defaultdict(list)
    meta={r["unit"]:r for r in read(d/"selection.csv")}
    locks={} if phase=="P1" else json.loads((d.parent/"fixed.lock.json").read_bytes())["k"]
    for r in raw:
        ident=r["job_id"]
        tok,fst,last=packets[ident]
        sec=float(r["seconds"])
        require(tok==int(r["output_tokens"])==1+int(r["decode_tokens"]) and
                fst==float(r["ttft"]) and last<=sec and abs(sec-fst-float(r["decode_seconds"]))<1e-9,"request clock")
        arm=r["method"]
        if arm!="ar":
            h=rr[ident]
            require(h["emitted"]==tok-1 and all(h[k]==int(r[k]) for k in ("rounds","accepted","proposed","decisions"))
                    and [h[i] for i in range(1,16)]==list(map(int,r["depth_hist"].split())),"ledger mismatch")
        ds,m=r["dataset"],r["model"]
        if phase=="P2" and arm.startswith("fixed"):
            require(int(arm[5:])==locks[m][ds],"stale fixed depth")
            arm="BestFixed"
        buckets[ds,m,arm].append((r["unit"],int(r["gpu"]),tok-1,tok,sec-fst,sec))
    rates={(r["dataset"],r["model"],r["arm"]):r for r in read(d/"stats/rates.csv")}
    require(set(buckets)==set(rates),"rate cells")
    errors=[]
    def match(x,y):
        delta=abs(float(x)-float(y))
        require(delta<1e-8,f"stats differ {x} vs {y}")
        errors.append(delta)
    for key,v in buckets.items():
        for j,metric in enumerate(("decode","e2e")):
            times=[math.fsum(x[4+j] for x in v if x[1]==g) for g in range(2)]
            nums=[sum(x[2+j] for x in v if x[1]==g) for g in range(2)]
            for g in range(2):
                match(nums[g]/times[g],rates[key][f"{metric}_gpu{g}"])
            match(sum(nums)/sum(times),rates[key][metric+"_tps"])
    proof=dict(run_id=d.name,stats_match=True,requests=n,packets=npack,rounds=nr)
    if phase=="P1":
        best={}
        for m in ("9B","4B"):
            best[m]={}
            for ds in ("MT","GSM","HE"):
                def cost(k):
                    v=buckets[ds,m,"fixed"+str(k)]
                    return -sum(x[2] for x in v)/math.fsum(x[4] for x in v)
                best[m][ds]=min(range(1,16),key=cost)
        require(best==json.loads((d/"stats/selected.json").read_bytes()),"P1 k")
        proof["k"]=best
    else:
        ef={(r["dataset"],r["model"],r["baseline"],r["metric"]):r for r in read(d/"stats/effects.csv")}
        require(len(ef)==84,"P2 comparisons")
        rng=np.random.Generator(np.random.PCG64(446))
        boot=collections.defaultdict(list)
        for ds in ("MT","GSM","HE"):
            groups=collections.defaultdict(list)
            for u,r in sorted(meta.items()):
                if r["dataset"]==ds:
                    groups[int(r["gpu"]),r["category"] if ds=="MT" else "*"].append(u)
            weights={}
            for group,units in sorted(groups.items()):
                cnt=len(units)
                weights[group]=np.vstack((np.ones(cnt),rng.multinomial(cnt,[1/cnt]*cnt,10000)))
            for m in ("9B","4B"):
                arms=sorted(k[2] for k in buckets if k[:2]==(ds,m))
                aggregate={};per={}
                for arm in arms:
                    v=collections.defaultdict(lambda:np.zeros(4))
                    for u,g,*vals in buckets[ds,m,arm]:
                        v[u]+=vals
                    pair=np.zeros((2,10001,4))
                    for group,units in sorted(groups.items()):
                        pair[group[0]]+=weights[group]@np.array([v[u] for u in units])
                    require(np.min(pair)>0,"missing tokens or timing")
                    aggregate[arm]=pair[:,:,:2]/pair[:,:,2:]
                    per[arm]=np.stack([v[u][2:] for u in sorted(v)])
                for arm in arms:
                    if arm=="linearTau11":
                        continue
                    ratio=aggregate["linearTau11"]/aggregate[arm]
                    gain=100*(np.sqrt(ratio[0]*ratio[1])-1)
                    for j,metric in enumerate(("decode","e2e")):
                        e=ef[ds,m,arm,metric]
                        lo,hi=np.percentile(gain[1:,j],[2.5,97.5])
                        for col,val in zip(("gain_pct","lo95","hi95","gpu0_pct","gpu1_pct"),
                                           (gain[0,j],lo,hi,100*(ratio[0,0,j]-1),100*(ratio[1,0,j]-1))):
                            match(e[col],val)
                        if arm=="BestFixed" and j==0:
                            left,right=np.percentile(gain[1:,j],[2.5/6,100-2.5/6])
                            match(e["lo_fwer"],left)
                            match(e["hi_fwer"],right)
                        delta=per[arm][:,j]-per["linearTau11"][:,j]
                        require([int(e[k]) for k in ("wins","ties","losses")]==
                                [int(sum(delta>0)),int(sum(delta==0)),int(sum(delta<0))],"unit W/T/L")
                        boot[m,metric,arm].append(1+gain[:,j]/100)
        means=read(d/"stats/average.csv")
        require(len(means)==28,"averages")
        for row in means:
            a,b,c=boot[row["model"],row["metric"],row["baseline"]]
            v=100*(np.cbrt(a*b*c)-1)
            for k,r in zip(("gain_pct","lo95","hi95"),(v[0],*np.percentile(v[1:],[2.5,97.5]))):
                match(row[k],r)
    proof.update(comparisons=len(errors),max_absolute_error=max(errors))
    put(d/"independent.json",proof)
    print(proof)
    return proof

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--phase",choices=["P1","P2"],required=True)
    a=p.parse_args()
    os.umask(0o077)
    root=a.root.resolve()
    recheck(root/(root.name+"_"+a.phase),a.phase)
