"""Cost-aware stopping policies fit exclusively on development prompts."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

from corpus import Data
from fit_early import SEEDS, Linear, name,standard
from plan import write
from policies import hibana,svip
from prepare import file_hash,read
from signals import vector

GROUPS=("speed8","speed32")
DEPTH=np.arange(3,8)
BASELINES=("fixed3","fixed4","fixed5","fixed6","fixed7","hibana","svip","svip-opt","dloop")
PRIMARY="F"
R=10_000


def orientation(n,t):
    value=max(n.sum(0)/t.sum(0))
    for _ in range(65):
        ix=(n-value*t).argmax(1)
        rows=np.arange(len(ix))
        q=n[rows,ix].sum()/t[rows,ix].sum()
        if abs(q-value)<1e-9:
            return ix+3,float(q)
        value=q
    raise ArithmeticError("oracle iteration did not converge")


def curve(p):
    return 1+np.minimum.accumulate(p,axis=-1).cumsum(axis=-1)[:,2:]


def terminal(p,cost,m,actions=None,rho=None):
    columns=np.array([k-3 for k in (DEPTH if actions is None else actions) if k>=m])
    c=curve(p)[:,columns]
    t=np.asarray([cost[k] for k in columns])
    score=c/t if rho is None else c-rho*t
    return columns[score.argmax(1)]+3


def saturated_counts(d,mask):
    y=d.c["y"][mask]
    n=d.c["n"][mask].mean(-1)
    t=d.c["t"][mask].mean(-1)
    q=np.prod(d.c["s"][mask,:3,0],axis=1)
    best,_=orientation(n,t)
    high=q>=.95
    return dict(prefixes=len(y),full7=int(y[:,6].sum()),oracle7=int((best==7).sum()),high=int(high.sum()),
                high_full7=int(y[high,6].sum()))


def timing(path, diagnostic=None):
    p=path/"requests"
    receipts={}
    for f in p.glob("*.json"):
        r=read(f)
        assert r["rounds_sha256"]==file_hash(path/"rounds"/f"{r['rid']}.json")
        if r["method"].startswith("forced-"):
            receipts[r["group"],r["key"],r["repeat"],r["method"]]=r
    stats={}
    for g in GROUPS:
        by=defaultdict(dict)
        for (group,k,rep,m),value in receipts.items():
            if group!=g:
                continue
            rows=read(path/"rounds"/f"{value['rid']}.json")
            by[k,rep][m[-1]]=rows
        pairs=defaultdict(list)
        parts=defaultdict(list)
        for case,recs in by.items():
            assert set(recs)==set("ABCDEFGH")
            for total in zip(*(recs[c] for c in "ABCDEFGH"),strict=True):
                observed=dict(zip("ABCDEFGH",total,strict=True))
                assert len({(r["before"],r["after"]) for r in total})==1
                for l,r in (("B","A"),("C","A"),("D","C"),("E","D"),("F","E"),
                            ("F","A"),("G","A"),("G","B"),("H","A")):
                    pairs[l+r].append((observed[l]["wall_ns"]-observed[r]["wall_ns"])*1e-9)
                for m,r in observed.items():
                    detail=r.get("timeline", ())
                    parts[(m,"wall")].append(r["wall_ns"]*1e-9)
                    parts[(m,"feature")].append(sum((e["end_ms"]-e["start_ms"])*1e-3 for e in detail if e["stage"]=="feature"))
                    parts[(m,"decision")].append(sum((e["end_ms"]-e["start_ms"])*1e-3 for e in detail if e["stage"]=="predict"))
                    parts[(m,"wait")].append(r["sync_ns"]*1e-9)
        # Difference-of-matched-wall estimates avoid charging GPU time again
        # when it was already inside a host scalar wait.
        deltas={m:float(np.median(v)) for m,v in pairs.items()}
        overhead=dict(split=max(0.,deltas["CA"]),feature=max(0.,deltas["DC"])/3.,
                      predictor=max(0.,deltas["ED"]),sync=max(0.,deltas["FE"]),
                      svip_eager=max(0.,deltas["GA"]),svip_opt=max(0.,deltas["HA"]))
        f=path/"read-cost"/f"{g}.json"
        if f.exists():
            overhead["actual_checks"]={int(k):v["host_seconds"] for k,v in read(f)["by_observed"].items()}
        stats[g]=dict(estimated=overhead,paired_deltas=deltas,n=len(pairs["CA"]),
                     gpu_and_cpu={a+b:float(np.median(v)) for (a,b),v in parts.items()})
    if diagnostic is not None and (diagnostic / "complete.json").exists():
        for g, row in timing(diagnostic).items():
            stats[g]["diagnostic_gpu_and_cpu"] = row["gpu_and_cpu"]
    return stats


def check_cost(over,seen):
    seen=np.asarray(seen)
    if "actual_checks" in over:
        keys={int(k):v for k,v in over["actual_checks"].items()}
        return np.asarray([keys[int(s)] for s in seen])
    return seen*over["feature"]+over["predictor"]+over["sync"]


def pack(actions,checks,segments,extra):
    return dict(k=np.asarray(actions,dtype=np.int16),checks=np.asarray(checks,dtype=np.int16),
        bursts=np.asarray(segments,dtype=np.int16),over=np.asarray(extra,np.float64))


def single(p,cost,m,over,acts=DEPTH):
    k=terminal(p,cost,m,acts)
    bursts=int(m>1)+(k>m)
    return pack(k,np.ones(len(p),int),bursts,np.full(len(p),over["split"]+check_cost(over,[m])[0]))


def walk(obs,pred,cost,over,kind,settings,values=None,rho=None):
    length=len(obs)
    k=np.zeros(length,np.int16)
    checks=np.zeros(length,np.int16)
    pieces=np.zeros(length,np.int16)
    extra=np.full(length,over["split"])
    visits=np.zeros((length,7),bool)
    jumped=np.ones(length,np.int16)
    current=np.full(length,settings if kind=="interval" else 1,int)
    while np.any(k==0):
        for m in range(1,8):
            ix=np.flatnonzero((current==m)&(k==0))
            if not len(ix):
                continue
            pieces[ix]+=m>jumped[ix]
            if m==7:
                k[ix]=7
                continue
            visits[ix,m]=True
            seen=m-np.maximum.reduce(np.where(visits[ix,:m],np.arange(m),0),axis=1)
            extra[ix]+=check_cost(over,seen)
            checks[ix]+=1
            pr=pred[m][ix]
            if kind=="interval":
                depth=terminal(pr,cost,m)
                keep=np.where(depth==m,m,min(7,m+settings)+8 if m+settings<7 else 7)
            elif kind=="uncertain":
                lo,hi=settings
                pout=np.minimum.accumulate(pr,axis=1)[:,m]
                low,high=min(m+1,7),min(m+4,7)
                keep=np.where(pout<lo,max(3,m),np.where(pout>=hi,high+8 if high<7 else high,
                                                     low+8 if low<7 else low))
            else:
                columns=np.arange(max(3,m)-3,5)
                term=curve(pr)[:,columns]-rho*cost[columns]
                estimates=[term]
                choices=list(columns+3)
                x=vector(obs[ix,:m],settings)
                for b,reg in sorted(values[m].items()):
                    means,std,w,c=reg["mean"],reg["std"],reg["w"],reg["b"]
                    v=Linear.design(x,np.asarray(means),np.asarray(std))@np.asarray(w)+c
                    estimates.append(v)
                    choices.append(m+int(b)+8)
                keep=np.asarray(choices)[np.concatenate(estimates,axis=1).argmax(1)]
            done=keep<=7
            k[ix[done]]=keep[done]
            pieces[ix[done]]+=keep[done]>m
            current[ix[~done]]=keep[~done]-8
            jumped[ix[~done]]=m
            assert np.all(current[ix[~done]]>m)
    return pack(k,checks,pieces,extra)


def ridge(x,y):
    avg,std=standard(x)
    z=Linear.design(x,avg,std)
    center=float(np.mean(y))
    w=np.linalg.solve(z.T@z+np.eye(z.shape[1])*50.,z.T@(y-center))
    return dict(mean=avg.tolist(),std=std.tolist(),w=w[:,None].tolist(),b=[center])


def tune_utility(obs,pred,meas,over,cost,family,rho):
    n,t=meas
    ii=np.arange(len(n))
    continuation={}
    value={}
    for m in range(6,0,-1):
        x=vector(obs[:,:m],family)
        columns=np.arange(max(3,m)-3,5)
        all_term=curve(pred[m])[:,columns]-rho*cost[columns]
        chosen=columns[all_term.argmax(1)]
        structure={}
        actual_y=[n[ii,chosen]-rho*t[ii,chosen]]
        scores=[all_term.max(1)]
        for b in range(1,min(4,6-m)+1):
            possible=value[m+b]-rho*check_cost(over,[b])[0]
            reg=ridge(x,possible)
            structure[b]=reg
            coeff=np.asarray(reg["w"])
            project=Linear.design(x,np.asarray(reg["mean"]),np.asarray(reg["std"]))@coeff+reg["b"][0]
            scores.append(project[:,0])
            actual_y.append(possible)
        continuation[m]=structure
        rr=np.asarray(scores).argmax(0)
        value[m]=np.asarray(actual_y)[rr,ii]
    return continuation


def rate(record,n,t):
    i=np.arange(len(n))
    k=record["k"]-3
    return float(n[i,k].sum()/(t[i,k]+record["over"]).sum())


def choose_h(ent,n,t,eager_cost):
    thresholds=np.unique(np.r_[0.,np.sqrt(np.quantile(np.maximum(0.,ent[:,2:6]),np.linspace(0,1,45))),30.])
    def trial(h):
        k=np.array([svip(e,h) for e in ent])
        return rate(pack(k,0,0,np.full(len(k),eager_cost)),n,t)
    return float(max(thresholds,key=trial))


def choose_loop(logp,n,t,cost):
    options=np.unique(np.r_[-100.,np.quantile(logp,np.linspace(0,1,55)),10.])
    return float(max(options,key=lambda h:rate(pack(np.where(logp<h,3,6),0,0,np.full(len(n),cost)),n,t)))


def calibration(obs,y,sec,prob,over,family):
    k0=y.sum(axis=0)/sec.sum(axis=0)
    rho=float(k0.max())
    cost=sec.mean(0)
    slope,start=np.polyfit(DEPTH-1,cost,1)
    slope=max(0.,float(slope/max(.001,start)))
    thresholds=choose_h(obs[:,:,4],y,sec,over["svip_opt"])
    dloop=choose_loop(obs[:,:3,6].sum(1),y,sec,over["split"]+check_cost(over,[3])[0])
    single_scores={m:rate(single(prob[m],cost,m,over),y,sec) for m in range(1,7)}
    interval_scores={b:rate(walk(obs,prob,cost,over,"interval",b),y,sec) for b in range(1,5)}
    trial=[(.20,.72),(.28,.75),(.35,.82),(.42,.88),(.49,.92),(.28,.85),(.35,.65)]
    uncertain_scores={band:rate(walk(obs,prob,cost,over,"uncertain",band),y,sec) for band in trial}
    util=tune_utility(obs,prob,(y,sec),over,cost,family,rho)
    return dict(cost=cost.tolist(),rho=rho,hibana_slope=slope,svip_h=thresholds,dloop=dloop,
                m=max(single_scores,key=single_scores.get),interval=max(interval_scores,key=interval_scores.get),
                single_training=single_scores,interval_training=interval_scores,
                uncertain_thresholds=max(uncertain_scores,key=uncertain_scores.get),utility=util,family=family)


def actions(config,over,obs,q,prob):
    n=len(obs)
    cost=np.asarray(config["cost"])
    all_methods={f"fixed{k}":pack(np.full(n,k),np.zeros(n),np.ones(n),np.zeros(n)) for k in DEPTH}
    estimated_hibana=np.array([hibana(p,config["hibana_slope"]) for p in q])
    all_methods["hibana"]=pack(estimated_hibana,np.ones(n),np.ones(n),np.zeros(n))
    for method in ("svip","svip-opt"):
        pick=np.asarray([svip(v,config["svip_h"]) for v in obs[:,:,4]])
        decisions=np.minimum(pick,6)-2
        charge=np.full(n,over["svip_eager" if method=="svip" else "svip_opt"])
        if method=="svip-opt":
            charge+=decisions*over["sync"]
        all_methods[method]=pack(pick,decisions,decisions+(pick==7),charge)
    pick=np.where(obs[:,:3,6].sum(1)<config["dloop"],3,6)
    all_methods["dloop"]=pack(pick,np.ones(n),1+(pick>3),np.full(n,over["split"]+check_cost(over,[3])[0]))
    for m in range(1,7):
        all_methods[f"S{m}"]=single(prob[m],cost,m,over)
        if m<=5:
            all_methods[f"common-S{m}"]=single(prob[m],cost,m,over,(5,6,7))
        if m<=3:
            for allowed in ((3,5,7),(3,6)):
                all_methods[f"S{m}-"+''.join(map(str,allowed))]=single(prob[m],cost,m,over,allowed)
    for b in range(1,5):
        all_methods[f"interval{b}"]=walk(obs,prob,cost,over,"interval",b)
    all_methods["interval"]=all_methods[f"interval{config['interval']}"]
    all_methods["single"]=all_methods[f"S{config['m']}"]
    all_methods["uncertain"]=walk(obs,prob,cost,over,"uncertain",config["uncertain_thresholds"])
    value={int(k):v for k,v in config["utility"].items()}
    all_methods["utility"]=walk(obs,prob,cost,over,"utility",config["family"],value,config["rho"])
    return all_methods


def weights(keys):
    _,ids=np.unique(keys,return_inverse=True)
    count=ids.max()+1
    return np.random.default_rng(3572081).multinomial(count,np.ones(count)/count,size=R),ids


def stat(d,subset,selected):
    n=d.c["n"][subset].mean(-1)
    a=d.c["a"][subset].mean(-1)
    t=d.c["t"][subset].mean(-1)
    i=np.arange(len(n))
    k,oracle=orientation(n,t)
    selected=dict(selected,oracle=pack(k,np.zeros(len(n)),np.ones(len(n)),np.zeros(len(n))))
    w,groups=weights(d.key[subset])
    metrics={}
    draw={}
    for method,row in selected.items():
        k=row["k"]-3
        n0=n[i,k]
        stage=t[i,k]
        phase=stage+row["over"]
        a0=a[i,k]
        res=dict(n=len(n),prompts=int(len(set(d.key[subset]))),k=float(row["k"].mean()),
                 accepted=float(a0.mean()),committed=float(n0.mean()),
                 discarded=float((row["k"]-a0).mean()),calls=float(row["checks"].mean()),
                 mean_burst=float((row["k"]-1).sum()/max(1,row["bursts"].sum())),
                 early_stop=float((row["k"]<7).mean()),depth_cap=float((row["k"]==7).mean()),
                 gross=float(n0.sum()/stage.sum()),net=float(n0.sum()/phase.sum()),
                 overhead_ms=float(1000*row["over"].mean()),counts=np.bincount(row["k"],minlength=8)[3:].tolist())
        b=lambda x:np.bincount(groups,weights=x,minlength=w.shape[1])
        draw[method]=(w@b(n0))/(w@b(phase))
        res["ci95"]=np.quantile(draw[method],[.025,.975]).tolist()
        metrics[method]=res
    ref=max((m for m in BASELINES if m.startswith("fixed")),key=lambda m:metrics[m]["net"])
    dynamic=max((m for m in BASELINES if not m.startswith("fixed")),key=lambda m:metrics[m]["net"])
    for method,row in metrics.items():
        row["vs_fixed_pct"]=float(100*(row["net"]/metrics[ref]["net"]-1))
        row["vs_fixed95_pct"]=np.quantile(100*(draw[method]/draw[ref]-1),[.025,.975]).tolist()
        row["vs_dynamic_pct"]=float(100*(row["net"]/metrics[dynamic]["net"]-1))
        row["vs_dynamic95_pct"]=np.quantile(100*(draw[method]/draw[dynamic]-1),[.025,.975]).tolist()
        room=oracle-metrics[ref]["net"]
        row["oracle_capture"]=(row["net"]-metrics[ref]["net"])/room if room>0 else None
        row["paired_pct"]={anchor:{
            "value":float(100*(row["net"]/metrics[anchor]["net"]-1)),
            "ci95":np.quantile(100*(draw[method]/draw[anchor]-1),[.025,.975]).tolist()}
            for anchor in ("single","interval","svip-opt","dloop","hibana") if anchor in metrics}
    return dict(fixed=ref,dynamic=dynamic,methods=metrics),selected


def fold_inputs(data,fit_dir,fold,training,held):
    tr,va={},{}
    for m in range(1,7):
        key=name(m,PRIMARY)
        with np.load(fit_dir/"fold-predictions"/f"{key}-{fold}.npz",allow_pickle=False) as f:
            assert np.array_equal(f["hashes"],data.hash[held])
            assert np.array_equal(f["fit_hashes"],data.hash[training])
            tr[m]=f["fit_pred"]
            va[m]=f["p"][0]
    return tr,va


def finalize(data,fit_dir,profile):
    dev=data.role=="development"
    time=timing(profile,profile.parent/"qualify")
    base=data.c
    archives=base["n"].mean(-1),base["t"].mean(-1)
    choices={}
    for fold,tr,held in data.folds():
        pfit,pheld=fold_inputs(data,fit_dir,fold,tr,held)
        for g in GROUPS:
            m=(data.group==g)
            training=tr&m
            hold=held&m
            prob={j:v[m[tr]] for j,v in pfit.items()}
            eval_prob={j:v[m[held]] for j,v in pheld.items()}
            over=time[g]["estimated"]
            cfg=calibration(data.c["s"][training],archives[0][training],archives[1][training],prob,over,PRIMARY)
            result=actions(cfg,over,base["s"][hold],base["q"][hold],eval_prob)
            for method,x in result.items():
                choices.setdefault((g,method),[]).append((np.flatnonzero(hold),x))
    metrics={}
    models={}
    groups={}
    with np.load(fit_dir/"out_of_fold.npz",allow_pickle=False) as archive:
        assert np.array_equal(archive["prefixes"],data.hash)
        for m in range(1,7):
            models[str(m)]=read(fit_dir/"frozen"/f"{name(m,PRIMARY)}-{SEEDS[0]}.json")
        for g in GROUPS:
            take=dev&(data.group==g)
            same={m:i for (grp,m),i in choices.items() if g==grp}
            joined={}
            for method,parts in same.items():
                seq=np.concatenate([i for i,_ in parts])
                order=np.argsort(seq)
                assert np.array_equal(seq[order],np.flatnonzero(take))
                joined[method]={k:np.concatenate([v[k] for _,v in parts])[order] for k in parts[0][1]}
            metrics[g],_=stat(data,take,joined)
            forecasts={m:archive[name(m,PRIMARY)][0,take] for m in range(1,7)}
            groups[g]=calibration(base["s"][take],archives[0][take],archives[1][take],
                                  forecasts,time[g]["estimated"],PRIMARY)
            gs=metrics[g]["methods"]
            groups[g]["m"]=max(range(1,7),key=lambda m:gs[f"S{m}"]["net"])
            groups[g]["interval"]=max(range(1,5),key=lambda b:gs[f"interval{b}"]["net"])
    write(fit_dir/"overhead.json",time)
    write(fit_dir/"policy-oof.json",metrics)
    write(fit_dir/"depth-cap.json",{g:saturated_counts(data,dev&(data.group==g)) for g in GROUPS})
    write(fit_dir/"decision.json",dict(groups=groups,models=models,overhead={g:v["estimated"] for g,v in time.items()},
        bootstrap=R,seed=SEEDS[0],test_plan_sha256=file_hash(fit_dir.parent/"new-test.json"),
        development_manifest_sha256=file_hash(fit_dir/"frozen/manifest.json"),
        scope="same-prefix development held prompts, no independent test trajectory used"))
    print("EARLY_POLICY_FROZEN",{g:(c["m"],c["interval"]) for g,c in groups.items()},flush=True)


def score(data,fit_dir,out):
    config=read(fit_dir/"decision.json")
    assert config["test_plan_sha256"]==file_hash(out.parent/"new-test.json")
    mask=data.role!="development"
    with np.load(out/"independent.npz",allow_pickle=False) as f:
        assert np.array_equal(data.hash[mask],f["prefixes"])
        p={m:f[name(m,PRIMARY)][0] for m in range(1,7)}
    reports={}
    details=[]
    for role in ("historical","recall","test"):
        if not np.any(data.role==role):
            continue
        table={}
        for g in GROUPS:
            include=(data.role==role)&(data.group==g)
            result=actions(config["groups"][g],config["overhead"][g],data.c["s"][include],
                           data.c["q"][include],{m:q[include[mask]] for m,q in p.items()})
            table[g],chosen=stat(data,include,result)
            for i,global_row in enumerate(np.flatnonzero(include)):
                details.append(dict(prefix=data.hash[global_row],key=data.key[global_row],group=g,role=role,
                    options={m:dict(k=int(s["k"][i]),overhead_ms=float(s["over"][i]*1000),checks=int(s["checks"][i]),
                                     bursts=int(s["bursts"][i])) for m,s in chosen.items()}))
        reports[role]=table
    write(out/"offline-policy.json",reports)
    write(out/"actions.json",details)
    print("EARLY_POLICY_SCORE",len(details),flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("fit","evaluate"))
    p.add_argument("root",type=Path)
    p.add_argument("archive",type=Path)
    p.add_argument("dense",type=Path)
    p.add_argument("--profile",type=Path)
    p.add_argument("--historical-only",action="store_true")
    arg=p.parse_args()
    data=Data(arg.root,arg.archive,arg.dense,arg.phase=="evaluate" and not arg.historical_only)
    if arg.phase=="fit":
        finalize(data,arg.root/"fit",arg.profile or arg.root/"results/overhead")
    else:
        score(data,arg.root/"fit",arg.root/("historical" if arg.historical_only else "analysis"))
