"""Prompt-cluster inference for prediction, marginal information and trends."""

from argparse import ArgumentParser
from collections import defaultdict
import csv
import gzip
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from corpus import Data
from fit_early import FAMILIES, SEEDS, name
from plan import write
from policy_early import GROUPS, R, check_cost, orientation, terminal
from prepare import read
from signals import trends


METRICS = ("auroc", "auprc", "bce", "brier", "ece")


def interval(x):
    q = np.asarray(x, dtype=float)
    q = q[np.isfinite(q)]
    return np.quantile(q, [.025, .975]).tolist() if len(q) else [None, None]


def cluster(keys, seed=12083):
    unique, mapping = np.unique(keys, return_inverse=True)
    generator = np.random.default_rng(seed)
    probabilities = np.full(len(unique), 1 / len(unique))
    draws = generator.multinomial(len(unique), probabilities, size=R).astype(np.float64)
    return np.vstack((np.ones(len(unique)), draws)), mapping


def pack(x, mapping, n):
    return np.bincount(mapping, weights=x, minlength=n)


def metric_draws(prob, y, mapping, w):
    order = np.argsort(-prob, kind="stable")
    p, true, codes = prob[order], y[order].astype(float), mapping[order]
    edges = np.flatnonzero(np.r_[True, np.diff(p) != 0])
    total = w @ pack(np.ones(len(y)), mapping, w.shape[1])
    safe = p.clip(1e-7, 1-1e-7)
    losses = -(true*np.log(safe)+(1-true)*np.log1p(-safe))
    bce = (w @ pack(losses,codes,w.shape[1])) / total
    brier = (w @ pack((true-p)**2,codes,w.shape[1])) / total
    ece = np.zeros(len(w))
    for b in range(10):
        chosen = np.minimum((p*10).astype(int),9)==b
        if chosen.any():
            gap = pack((p-true)*chosen,codes,w.shape[1])
            ece += np.abs(w @ gap)
    auc, ap = [], []
    for i in range(0,len(w),256):
        weight = w[i:i+256,codes]
        hit = np.add.reduceat(weight*true,edges,axis=1)
        miss = np.add.reduceat(weight*(1-true),edges,axis=1)
        tp = hit.cumsum(axis=1)
        fp = miss.cumsum(axis=1)
        seen = hit.sum(1)
        negatives = miss.sum(1)
        with np.errstate(invalid="ignore",divide="ignore"):
            auc.extend(((hit*(negatives[:,None]-fp+.5*miss)).sum(1)/(seen*negatives)).tolist())
            precision = np.divide(tp,tp+fp,out=np.zeros_like(tp),where=(tp+fp)>0)
            ap.extend(((hit*precision).sum(1)/seen).tolist())
    return dict(auroc=np.asarray(auc),auprc=np.asarray(ap),bce=bce,brier=brier,ece=ece/total)


def summarize(distributions):
    return {k:dict(value=float(v[0]) if np.isfinite(v[0]) else None,ci95=interval(v[1:]))
            for k,v in distributions.items()}


def seed_average(p, y, mapping, boot):
    individual=[metric_draws(prob,y,mapping,boot) for prob in p]
    avg={metric:np.mean([r[metric] for r in individual],axis=0) for metric in METRICS}
    single={str(seed):{k:(float(v[0]) if np.isfinite(v[0]) else None) for k,v in row.items()}
            for seed,row in zip(SEEDS,individual,strict=True)}
    return avg,single


def gains(a, b):
    return {k:(b[k]-a[k])*(1 if k in ("auroc","auprc") else -1) for k in METRICS}


def averages(x,mapping,boot):
    return (boot @ pack(x,mapping,boot.shape[1]))/(boot @ pack(np.ones(len(x)),mapping,boot.shape[1]))


def survival(y, mapping, boot):
    result=[]
    for j in range(7):
        good = pack(y[:,j],mapping,boot.shape[1])
        reached = pack(y[:,j-1] if j else np.ones(len(y)),mapping,boot.shape[1])
        with np.errstate(invalid="ignore",divide="ignore"):
            conditional=(boot@good)/(boot@reached)
        result.append(dict(position=j+1,all_pass=int(y[:,j].sum()),previous_pass=int(reached.sum()),
                           **summarize(dict(
                               survival=averages(y[:,j],mapping,boot),conditional=conditional))))
    return result


def marginal_rewards(d, selected, predictions, m, cfg, overhead, mapping, boot):
    allowed=tuple(range(max(3,m),8))
    n=d.c["n"][selected].mean(-1)
    t=d.c["t"][selected].mean(-1)
    r=cfg["rho"]
    # The earlier and later predictor have exactly the same feasible actions.
    model_cost=np.asarray(cfg["cost"])
    idx=np.arange(len(n))
    result={}
    for seed,(left,right) in enumerate(zip(predictions[name(m-1,"base")],
                                          predictions[name(m,"base")],strict=True)):
        k0=terminal(left,model_cost,m,allowed,rho=r)-3
        k1=terminal(right,model_cost,m,allowed,rho=r)-3
        reward=(n[idx,k1]-n[idx,k0])-r*(t[idx,k1]-t[idx,k0])
        extra=check_cost(overhead,[m])[0]-(check_cost(overhead,[m-1])[0] if m>1 else 0)
        if m==1:
            extra+=overhead["split"]
        result[seed]=dict(gross=averages(reward,mapping,boot),net=averages(reward-r*extra,mapping,boot))
    return summarize({k:np.mean([x[k] for x in result.values()],axis=0) for k in ("gross","net")})


def trend_comparison(data, chosen, boot, mapping):
    obs=data.c["s"][chosen,:3]
    types=trends(obs[:,:,0])
    x=data.c["x"][chosen]
    z=np.column_stack((obs[:,:,6].sum(1),obs[:,:,0].min(1),x[:,2],x[:,1]-x[:,0]))
    gap=np.array([.35,.10,.05,.30])
    keys=data.key[chosen]
    y=data.c["extra"][chosen]
    n=data.c["n"][chosen].mean(-1)
    t=data.c["t"][chosen].mean(-1)
    best,_=orientation(n,t)
    stable=np.flatnonzero(types=="steady")
    lines=[]
    for case in ("rising","steady","falling","sharp-drop","down-up","up-down"):
        arm=np.flatnonzero(types==case)
        if case=="steady":
            chosen_l,chosen_r=arm,arm
        elif not len(arm) or not len(stable):
            chosen_l,chosen_r=np.array([],dtype=int),np.array([],dtype=int)
        else:
            left,right=z[arm]/gap,z[stable]/gap
            distance=cdist(left,right)
            outside=(np.abs(left[:,None]-right[None,:])>1).any(axis=2)
            distance[outside|(keys[arm,None]==keys[None,stable])]=np.inf
            possible=np.argwhere(np.isfinite(distance))
            repeat_l,repeat_r=set(),set()
            pairs=[]
            for i,j in sorted(possible,key=lambda ix:distance[tuple(ix)]):
                if i in repeat_l or j in repeat_r:
                    continue
                repeat_l.add(i)
                repeat_r.add(j)
                pairs.append((arm[i],stable[j]))
            chosen_l,chosen_r=np.asarray(pairs,dtype=int).reshape(-1,2).T
        values={}
        if len(chosen_l):
            w=boot[:,mapping[chosen_l]]
            if case!="steady":
                w=w*boot[:,mapping[chosen_r]]
            with np.errstate(invalid="ignore",divide="ignore"):
                means=(w@y[chosen_l])/w.sum(1,keepdims=True)
                paired=(w@(y[chosen_l].astype(float)-y[chosen_r]))/w.sum(1,keepdims=True)
                oracle=(w@best[chosen_l])/w.sum(1)
            values=dict(y=summarize({f"Y{j+4}":means[:,j] for j in range(4)}),
                        vs_matched_steady=summarize({f"Y{j+4}":paired[:,j] for j in range(4)}),
                        k=summarize(dict(k=oracle))["k"])
            if len(set(keys[chosen_l]))<5:
                for metric in (*values["y"].values(),*values["vs_matched_steady"].values(),values["k"]):
                    metric["ci95"]=[None,None]
        selected_hashes=data.hash[chosen]
        lines.append(dict(trend=case,total=len(arm),matched=len(chosen_l),matched_prompts=len(set(keys[chosen_l])),pairs=[
            [selected_hashes[i],selected_hashes[j]]
            for i,j in zip(chosen_l,chosen_r,strict=True)],**values))
    return lines


def difficulty(data,root):
    file=root/"analysis"/"actions.json"
    if not file.exists():
        return {}
    chosen={row["prefix"]:row["options"] for row in read(file) if row["role"]=="test"}
    results={}
    first=data.c["s"][:,0,0]
    for group in GROUPS:
        dev=(data.role=="development")&(data.group==group)
        held=(data.role=="test")&(data.group==group)
        cut=np.quantile(first[dev],[.25,.5,.75])
        tercile=np.searchsorted(cut,first[held],side="right")
        n=data.c["n"][held].mean(-1)
        t=data.c["t"][held].mean(-1)
        idx=np.arange(len(n))
        best,rho=orientation(n,t)
        opt=[chosen[h] for h in data.hash[held]]
        score=[]
        for m in range(1,7):
            actions=[s[f"S{m}"] for s in opt]
            k=np.asarray([x["k"] for x in actions])-3
            charge=np.asarray([x["overhead_ms"] for x in actions])*1e-3
            score.append(n[idx,k]-rho*(t[idx,k]+charge))
        observation=np.asarray(score).argmax(0)+1
        results[group]=dict(confidence_quartiles=cut.tolist(),rows=[
            dict(quartile=j+1,prefixes=int((tercile==j).sum()),
                 depth=np.bincount(best[tercile==j]-3,minlength=5).tolist(),
                 observation=np.bincount(observation[tercile==j]-1,minlength=6).tolist()) for j in range(4)])
    return results


def generation_stages(data,actions_path):
    if not actions_path.exists():
        return {}
    actions={row["prefix"]:row["options"] for row in read(actions_path) if row["role"]=="test"}
    methods=tuple(f"S{m}" for m in range(1,7))+("interval","uncertain","utility")
    result={}
    for group in GROUPS:
        held=(data.role=="test")&(data.group==group)
        if not held.any():
            continue
        meta=[record for record,selected in zip(data.meta,held,strict=True) if selected]
        rows=[actions[record["prefix"]] for record in meta]
        relative=np.array([r["position"]/(r["position"]+r["distance_to_stop"]) for r in meta])
        stages=np.minimum((3*relative).astype(int),2)
        keys=data.key[held]
        w,indices=cluster(keys)
        n=data.c["n"][held].mean(-1)
        t=data.c["t"][held].mean(-1)
        lookup=np.arange(len(rows))
        rates={}
        for method in methods:
            chosen=[row[method] for row in rows]
            k=np.asarray([x["k"] for x in chosen])-3
            cost=np.asarray([x["overhead_ms"] for x in chosen])*1e-3
            by_stage=[]
            for phase in range(3):
                mask=stages==phase
                points=w@pack(n[lookup,k]*mask,indices,w.shape[1])
                elapsed=w@pack((t[lookup,k]+cost)*mask,indices,w.shape[1])
                with np.errstate(divide="ignore",invalid="ignore"):
                    by_stage.append(points/elapsed)
            rates[method]=np.asarray(by_stage)
        gains={method:100*(rates[method]/rates["interval"]-1.) for method in ("uncertain","utility")}
        result[group]=dict(rows=[
            dict(stage=phase+1,prefixes=int((stages==phase).sum()),
                 prompts=len(set(keys[stages==phase])),
                 tok_s={method:summarize(dict(rate=value[phase]))["rate"] for method,value in rates.items()},
                 vs_interval_pct={method:summarize(dict(gain=value[phase]))["gain"] for method,value in gains.items()})
            for phase in range(3)],
            difference_late_minus_early={method:summarize(dict(gain=value[2]-value[0]))["gain"]
                                         for method,value in gains.items()})
    return result


def save_predictions(dst,data,include,engines):
    meta=[r for r,i in zip(data.meta,include,strict=True) if i]
    headers=("prefix","group","role","key","position","m","family","seed","Y4","Y5","Y6","Y7",
             "p_Y4","p_Y5","p_Y6","p_Y7")
    with gzip.open(dst,"wt",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(headers)
        for m,f in FAMILIES:
            for seed,p in zip(SEEDS,engines[name(m,f)],strict=True):
                for row, values in zip(meta,p,strict=True):
                    writer.writerow([*(row[key] for key in ("prefix","group","role","key","position")),m,f,seed,
                        *(row[f"y{j}"] if j>m else "" for j in range(4,8)),
                        *(float(values[j-1]) if j>m else "" for j in range(4,8))])


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("archive",type=Path)
    parser.add_argument("dense",type=Path)
    parser.add_argument("--dev-only",action="store_true")
    parser.add_argument("--historical-only",action="store_true")
    opt=parser.parse_args()
    root=opt.root
    assert not (opt.dev_only and opt.historical_only)
    data=Data(root,opt.archive,opt.dense,not opt.dev_only and not opt.historical_only,
              allow_partial=opt.dev_only)
    out=root/("development" if opt.dev_only else ("historical" if opt.historical_only else "analysis"))
    out.mkdir(exist_ok=True)
    decision_path=root/"fit"/"decision.json"
    controller=read(decision_path) if decision_path.exists() else None
    dev=data.role=="development"
    scopes=("development",) if opt.dev_only else ("historical","recall") if opt.historical_only else (
        "development","historical","recall","test")
    table=[]
    auc_gains=[]
    all_trends={}
    y_counts={}
    utility={}
    common_targets={}
    stage_metrics=generation_stages(data,root/"analysis"/"actions.json") if "test" in scopes else {}
    folds=np.load(root/"fit"/"out_of_fold.npz",allow_pickle=False)
    lookup={p:i for i,p in enumerate(folds["prefixes"])}
    exact=np.asarray([lookup[h] for h in data.hash[dev]])
    maps={"development":{name(m,f):folds[name(m,f)][:,exact] for m,f in FAMILIES}}
    if not opt.dev_only:
        with np.load(out/"independent.npz",allow_pickle=False) as score:
            assert np.array_equal(score["prefixes"],data.hash[~dev])
            maps["independent"]={name(m,f):score[name(m,f)] for m,f in FAMILIES}
        save_predictions(out/"per-prefix-predictions.csv.gz",data,~dev,maps["independent"])
    for role in scopes:
        use=(data.role==role)
        scores=maps["development" if role=="development" else "independent"]
        scope=dev if role=="development" else ~dev
        for group in GROUPS:
            chosen=use&(data.group==group)
            if not chosen.any():
                continue
            key=(role,group)
            dkey='/'.join(key)
            boot,mapping=cluster(data.key[chosen])
            ps={k:v[:,chosen[scope],:] for k,v in scores.items()}
            y=data.c["y"][chosen]
            y_counts[dkey]=survival(y,mapping,boot)
            draws={}
            for m,f in FAMILIES:
                labels=range(max(m+1,4),8)
                # Historical sets serve provenance and do not drive hypothesis testing.
                if role in ("historical","recall") and f not in ("base","F","G"):
                    continue
                for j in labels:
                    result,seeds=seed_average(ps[name(m,f)][:,:,j-1],y[:,j-1],mapping,boot)
                    draws[m,f,j]=result
                    table.append(dict(role=role,group=group,m=m,family=f,label=f"Y{j}",prefixes=len(y),
                         prompts=len(set(data.key[chosen])),positive=int(y[:,j-1].sum()),
                         metrics=summarize(result),training_seeds=seeds))
            for m in range(1,7):
                for j in range(max(m+1,4),8):
                    g=gains(draws[m-1,"base",j],draws[m,"base",j])
                    auc_gains.append(dict(role=role,group=group,kind="additional-observation",m=m,label=f"Y{j}",metrics=summarize(g)))
                    if m>1:
                        last=gains(draws[m-2,"base",j],draws[m-1,"base",j])
                        delta={metric:g[metric]-last[metric] for metric in METRICS}
                        auc_gains.append(dict(role=role,group=group,kind="change-in-marginal-gain",m=m,
                                              label=f"Y{j}",metrics=summarize(delta)))
                if controller is not None:
                    utility.setdefault(dkey,{})[str(m)]=marginal_rewards(data,chosen,ps,m,
                        controller["groups"][group],controller["overhead"][group],mapping,boot)
            for f in ("G","H","I","shuffle"):
                for j in range(4,8):
                    if (3,f,j) in draws:
                        g=gains(draws[3,"F",j],draws[3,f,j])
                        auc_gains.append(dict(role=role,group=group,kind=f+"-vs-F",m=3,label=f"Y{j}",metrics=summarize(g)))
            common_targets[dkey]=[
                dict(m=m,prompts=len(set(data.key[chosen])),prefixes=len(y),
                     metrics=summarize({metric:np.mean([draws[m,"base",j][metric] for j in range(4,8)],axis=0)
                                        for metric in METRICS})) for m in range(4)]
            all_trends[dkey]=trend_comparison(data,chosen,boot,mapping)
            write(out/"information.json",dict(prediction=table,marginal=auc_gains,
                survival=y_counts,trends=all_trends,reward=utility,difficulty=difficulty(data,root),
                common_targets=common_targets,bootstrap=R,
                generation_stages=stage_metrics))
            print("EARLY_INFORMATION",role,group,len(y),flush=True)
    write(out/"complete.json",dict(passed=True,groups=len(y_counts),bootstrap=R))


if __name__=="__main__":
    main()
