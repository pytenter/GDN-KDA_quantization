"""CPU statistics for a fully audited phase. No P2 depth search or cross-validation."""
from __future__ import annotations
import argparse, math, os
from pathlib import Path
import numpy as np
from plan import (MODELS,TASKS,ROLES,TAU,SEED,phase_dir,validate_run,make_choice,check,put,csvbytes)
B=10_000

def weights(units,meta,ds,rng):
    # PCG64 stream: MT,GSM,HE. Ascending GPU, category, then lexical unit ID.
    gpu=np.array([int(meta[u]["gpu"]) for u in units])
    ids=np.array([meta[u]["category"] if ds=="MT" else "*" for u in units])
    w=np.ones((B+1,len(units)),float)
    for g in (0,1):
        for category in sorted(set(ids[gpu==g])):
            sel=(gpu==g)&(ids==category)
            n=int(sel.sum())
            check(n==(4 if ds=="MT" else 64),"bootstrap stratum")
            w[1:,sel]=rng.multinomial(n,[1/n]*n,size=B)
    return w,gpu

def statistics(q,index,meta):
    stage=q["phase"]
    arms=ROLES[stage]
    test=stage=="P2"
    rng=np.random.Generator(np.random.PCG64(SEED))
    rates=[]
    effects=[]
    averages={}
    for ds in TASKS:
        keys=sorted(u for u,x in meta.items() if x["dataset"]==ds)
        turns=(1,2) if ds=="MT" else (1,)
        if test:
            w,gpu=weights(keys,meta,ds,rng)
        else:
            w=np.ones((1,len(keys)))
            gpu=np.array([int(meta[u]["gpu"]) for u in keys])
        for m in MODELS:
            def data(u,a):
                return [index[m,u,t,a] for t in turns]
            def total(u,a,k):
                return sum(float(r[k]) for r in data(u,a))
            durations=np.array([[[total(u,a,k) for k in ("decode_seconds","seconds")] for a in arms] for u in keys])
            outputs=np.array([[total(u,"ar",k) for k in ("decode_tokens","output_tokens")] for u in keys])
            Z=np.zeros((len(w),2,len(arms),2))
            N=np.zeros((len(w),2,2))
            for g in (0,1):
                sel=gpu==g
                Z[:,g]=(w[:,sel]@durations[sel].reshape(int(sel.sum()),-1)).reshape(len(w),len(arms),2)
                N[:,g]=w[:,sel]@outputs[sel]
            check(np.all(Z>0) and np.all(N>0),"empty speed cell")
            for i,a in enumerate(arms):
                allrows=[r for u in keys for r in data(u,a)]
                actual={r["method"] for r in allrows}
                check(len(actual)==1,"depth inconsistent across units")
                elapsed=Z[0,:,i].sum(axis=0)
                rec=dict(model=m,dataset=ds,arm=a,method=next(iter(actual)),subjects=len(keys),requests=len(allrows),
                         ttft_ms=1000*math.fsum(float(r["ttft"]) for r in allrows)/len(allrows))
                for c,metric in enumerate(("decode","e2e")):
                    rec[metric+"_tps"]=N[0,:,c].sum()/elapsed[c]
                    rec[metric+"_xAR"]=np.sqrt((Z[0,:,0,c]/Z[0,:,i,c]).prod())
                    for g in (0,1):
                        rec[f"{metric}_gpu{g}"]=N[0,g,c]/Z[0,g,i,c]
                    if not test or a==TAU:
                        continue
                    j=arms.index(TAU)
                    # Delivered counts match AR, so throughput ratio equals inverse time ratio.
                    ratio=Z[:,:,i,c]/Z[:,:,j,c]
                    ln=np.log(ratio).mean(axis=1)
                    vals=100*np.expm1(ln)
                    primary=(metric=="decode" and a=="BestFixed")
                    lo,hi=np.quantile(vals[1:],[.025,.975])
                    blo,bhi=np.quantile(vals[1:],[.025/6,1-.025/6]) if primary else ("","")
                    diff=durations[:,i,c]-durations[:,j,c]
                    effects.append(dict(model=m,dataset=ds,metric=metric,baseline=a,physical=rec["method"],
                          units=len(keys),gain_pct=vals[0],lo95=lo,hi95=hi,lo_fwer=blo,hi_fwer=bhi,
                          gpu0_pct=100*(ratio[0,0]-1),gpu1_pct=100*(ratio[0,1]-1),wins=int((diff>0).sum()),
                          ties=int((diff==0).sum()),losses=int((diff<0).sum())))
                    averages.setdefault((m,metric,a),[]).append(ln)
                diagnostics=("mean_k","mean_accepted","tokens_per_round","round_ms","over8_pct","decisions_per_round")
                rec.update(dict.fromkeys(diagnostics,""))
                if a!="ar":
                    def tot(k):return sum(int(r[k]) for r in allrows)
                    nr=tot("rounds")
                    check(nr>0,"no emitting rounds")
                    deep=sum(sum(map(int,r["depth_hist"].split()[8:])) for r in allrows)
                    rec.update(mean_k=tot("proposed")/nr,mean_accepted=tot("accepted")/nr,
                        tokens_per_round=tot("decode_tokens")/nr,round_ms=1000*elapsed[0]/nr,
                        over8_pct=100*deep/nr,decisions_per_round=tot("decisions")/nr)
                rates.append(rec)
    avg=[]
    for (m,metric,a),logs in averages.items():
        check(len(logs)==3,"need all datasets")
        v=100*np.expm1(np.mean(logs,axis=0))
        lo,hi=np.quantile(v[1:],[.025,.975])
        avg.append(dict(model=m,metric=metric,baseline=a,gain_pct=v[0],lo95=lo,hi95=hi))
    return rates,effects,avg

def score(root,stage):
    d=phase_dir(root,stage)
    q,idx,meta=validate_run(d,stage)
    rates,effects,avg=statistics(q,idx,meta)
    out=d/"stats"
    put(out/"rates.csv",csvbytes(rates))
    if stage=="P1":
        k,rank=make_choice(idx)
        check(len(rates)==102 and len(rank)==90,"wrong grid")
        put(out/"depth.csv",csvbytes(rank))
        put(out/"selected.json",k)
        print("P1 development selection",k)
    else:
        check(len(rates)==48 and len(effects)==84 and len(avg)==28,"wrong table")
        put(out/"effects.csv",csvbytes(effects))
        put(out/"average.csv",csvbytes(avg))
        put(out/"summary.json",dict(phase=stage,requests=q["physical"],depth=q["fixed_depth"],
                    seed=SEED,bootstrap=B,primary="six decode gains over frozen BestFixed",
                    adjusted="Bonferroni two-sided family 0.05 / 6, percentile intervals",
                    aggregate="equal-log ratios across GPUs, then tasks; pointwise 95% CI"))
        print("P2 complete: 48 rates, 84 paired comparisons, 28 across-task averages")
    return rates,effects,avg

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--phase",choices=["P1","P2"],required=True)
    a=p.parse_args()
    os.umask(0o077)
    score(a.root.resolve(),a.phase)
