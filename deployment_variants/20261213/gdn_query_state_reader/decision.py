"""Freeze cross-fitted cost models and assess depth choices with measured costs."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

from analyze import band, grouped_weights, held_timing_oracle, oracle, ratio, svip_fit
from models import Transform, prediction, prepare, restore
from plan import write
from policies import hibana, svip
from prepare import file_hash, read
from reader_data import Corpus
from train_reader import SEEDS

GROUPS=("speed8","speed32")
READERS=tuple("HIJKLM")
POLICIES=("B","C","F","G",*READERS,"N")
DEPTH=np.arange(3,8)
SETS=((3,4,5,6,7),(3,5,7))
CONTROLS=("Fixed3","Fixed4","Fixed5","Fixed6","Fixed7","Hibana","SVIP","DLoop-3/6","B","C","F","N")


def design(data):
    z=data.cols
    return np.column_stack((z["context"][:,2],z["context"][:,1],z["ring"][:,0],
                            z["ring"][:,0]**2,z["flush"]))


def fit_cost(data,mask):
    x=design(data)[mask]
    y=data.cols["sec"][mask].mean(-1)
    mean=x.mean(0)
    scale=np.maximum(x.std(0),.05)
    x=(x-mean)/scale
    center=y.mean(0)
    beta=np.linalg.solve(x.T@x+np.eye(x.shape[1])*25,x.T@(y-center))
    slope,initial=np.polyfit(DEPTH-1,center,1)
    cost=np.quantile(y,[.05,.95],axis=0)
    return dict(mean=mean.tolist(),scale=scale.tolist(),intercept=center.tolist(),beta=beta.tolist(),
                lower=cost[0].tolist(),upper=cost[1].tolist(),
                hibana_slope=max(float(slope/max(float(initial),.001)),0.0))


def estimate(x,model):
    d=((x-np.asarray(model["mean"]))/model["scale"])@np.asarray(model["beta"])+model["intercept"]
    return np.clip(d,model["lower"],model["upper"])


def choice(prob,cost,added_seconds,depths):
    survival=np.minimum.accumulate(prob,axis=-1)
    expected=(1+np.cumsum(survival,axis=-1))[:,DEPTH-1]
    index=np.asarray(depths)-3
    scores=expected[:,index]/(cost[:,index]+added_seconds)
    return np.asarray(depths)[scores.argmax(-1)]


def block_gate(conf,token,sec):
    # One block after proposal 3; another possible block contributes exactly 3 proposals.
    grid=np.unique(np.r_[-np.inf,np.quantile(conf,np.linspace(0,1,51)),np.inf])
    best=max(grid,key=lambda x:ratio(token,sec,np.where(conf>=x,6,3)))
    return None if not np.isfinite(best) else float(best),bool(best<0)


def get_profile(path):
    result=read(path)
    overhead={}
    for m in POLICIES:
        rows=[r for r in result["methods"] if r["method"]==m and r["path"]=="live"]
        assert rows,m
        overhead[m]=float(np.median([r["sync_wall_with_inputs_ms"] for r in rows]))/1000.
    overhead.update(Hibana=result["cpu_controls"]["hibana_ms"]/1000.,
                    SVIP=result["entropy"]["sync_wall_ms"]/1000.,
                    **{"DLoop-3/6":result["dloop"]["sync_wall_ms"]/1000.})
    return overhead


def expected_net(depth,pred,model_cost,overhead):
    added=overhead if np.ndim(overhead)==0 else overhead[:,None]
    return choice(pred,model_cost,added,depth)

def pick_oracle(tokens,seconds,depths):
    if tuple(depths)==tuple(DEPTH):
        return oracle(tokens,seconds)[0]
    # Fractional optimization restricted to permitted physical graph widths.
    cols=np.asarray(depths)-3
    n,t=tokens[:,cols],seconds[:,cols]
    rate=max(n.sum(0)/t.sum(0))
    for _ in range(60):
        choice=(n-rate*t).argmax(1)
        rows=np.arange(len(choice))
        next_rate=n[rows,choice].sum()/t[rows,choice].sum()
        if abs(next_rate-rate)<1e-9:
            return np.asarray(depths)[choice]
        rate=next_rate
    raise RuntimeError("restricted oracle ratio did not converge")


def fold_policy(data,train,held,prob,overhead,depths):
    z=data.cols
    values={}
    forecasts={}
    grid=depths
    for group in GROUPS:
        fit=train&(data.group==group)
        take=held&(data.group==group)
        if not take.any():
            continue
        model=fit_cost(data,fit)
        x=design(data)[take]
        d=estimate(x,model)
        a=z["commit"][fit].mean(-1)
        b=z["sec"][fit].mean(-1)
        entropy=z["svip_entropy"]
        confidence=np.log(np.maximum(z["draft"][:,:,0],1e-30)).sum(axis=1)
        threshold=svip_fit(entropy[fit],a,b)
        gate,always=block_gate(confidence[fit],a,b)
        choices={}
        for k in DEPTH:
            choices[f"Fixed{k}"]=np.full(take.sum(),k)
        choices["Hibana"]=np.array([hibana(q,model["hibana_slope"]) for q in z["q"][take]])
        choices["SVIP"]=np.array([svip(e,threshold) for e in entropy[take]])
        choices["DLoop-3/6"]=np.where(always if gate is None else confidence[take]>=gate,
                                   np.full(take.sum(),6),np.full(take.sum(),3))
        added={}
        added["SVIP"]=(np.minimum(choices["SVIP"],6)-2)*overhead["SVIP"]
        for m in POLICIES:
            p=prob[m][take]
            choices[m]=expected_net(grid,p,d,overhead[m])
        choices["Oracle"]=pick_oracle(z["commit"][take].mean(-1),z["sec"][take].mean(-1),depths)
        for m in choices:
            extra=added.get(m,np.full(take.sum(),overhead.get(m,0.0)))
            values[(group,m)]=dict(rows=np.flatnonzero(take),action=choices[m],overhead=extra)
        forecasts[group]=dict(cost=model,svip=threshold,dloop=gate,dloop_always=always)
    return values,forecasts


def apply_frozen(data,scope,prob,overhead,models,depths):
    values={}
    for g in GROUPS:
        take=scope&(data.group==g)
        if not take.any():
            continue
        n=take.sum()
        z=data.cols
        model=models[g]
        d=estimate(design(data)[take],model["cost"])
        options={f"Fixed{k}":np.full(n,k) for k in DEPTH}
        options["Hibana"]=np.asarray([hibana(q,model["cost"]["hibana_slope"]) for q in z["q"][take]])
        options["SVIP"]=np.asarray([svip(x,model["svip"]) for x in z["svip_entropy"][take]])
        high=(np.log(np.maximum(z["draft"][take,:,0],1e-30)).sum(-1)>=model["dloop"]
             if model["dloop"] is not None else np.full(n,model["dloop_always"]))
        options["DLoop-3/6"]=np.where(high,6,3)
        for m in POLICIES:
            options[m]=expected_net(depths,prob[m][take],d,overhead[m])
        options["Oracle"]=pick_oracle(z["commit"][take].mean(-1),z["sec"][take].mean(-1),depths)
        for m,actions in options.items():
            extra=np.full(n,overhead.get(m,0.0))
            if m=="SVIP":
                extra=overhead[m]*(np.minimum(actions,6)-2)
            values[(g,m)]=dict(rows=np.flatnonzero(take),action=actions,overhead=extra)
    return values

def cross_fit(data,predictions,overhead,depths):
    collected={}
    for _,train,held in data.folds():
        pairs,_=fold_policy(data,train,held,predictions,overhead,depths)
        for key,item in pairs.items():
            collected.setdefault(key,[]).append(item)
    joined={}
    for key,items in collected.items():
        combined={k:np.concatenate([item[k] for item in items]) for k in items[0]}
        order=np.argsort(combined["rows"])
        joined[key]={k:v[order] for k,v in combined.items()}
    return joined


def chosen_measurements(data,record):
    rows=record["rows"]
    k=record["action"]-3
    n=data.cols["commit"][rows,k].astype(float)
    t=data.cols["sec"][rows,k].astype(float)
    a=data.cols["accepted"][rows,k].astype(float)
    return n,t,a


def population(data,records,fixed_refs=None,control_refs=None):
    results={}
    for g in GROUPS:
        group={m:r for (name,m),r in records.items() if name==g}
        if not group:
            continue
        keys=next(iter(group.values()))["rows"]
        assert all(np.array_equal(r["rows"],keys) for r in group.values())
        weights=grouped_weights(data.key[keys],1200)
        output={}
        draws={}
        for m,r in group.items():
            n,t,a=chosen_measurements(data,r)
            depth=r["action"]
            calls=(np.minimum(depth,6)-2 if m=="SVIP"
                   else np.full(len(depth),0 if m.startswith("Fixed") or m=="Oracle" else 1))
            added=r["overhead"]
            local_t=t+added[:,None]
            output[m]=dict(n=len(n),prompts=len(np.unique(data.key[keys])),tokens=float(n.sum()),
                           seconds=float(t.sum()),gross=float(n.sum()/t.sum()),net=float(n.sum()/local_t.sum()),
                           overhead_ms=float(added.mean()*1000),base_ms=float(t.mean()*1000),
                           per_repeat_gross=(n.sum(0)/t.sum(0)).tolist(),per_repeat_net=(n.sum(0)/local_t.sum(0)).tolist(),
                           mean_k=float(depth.mean()),accepts=float(a.mean()),commit=float(n.mean()),
                           rejected=int((depth[:,None]-a).sum()),wasted_per_round=float((depth[:,None]-a).mean()),
                           calls=float(calls.mean()),depth_counts=[int(np.sum(depth==k)) for k in DEPTH])
            draws[m]=(weights@n.mean(-1))/(weights@local_t.mean(-1))
        best_fixed_observed=max((m for m in group if m.startswith("Fixed")),key=lambda m:output[m]["net"])
        best_control_observed=max(CONTROLS,key=lambda m:output[m]["net"])
        f_ref=best_fixed_observed if fixed_refs is None else fixed_refs[g]
        c_ref=best_control_observed if control_refs is None else control_refs[g]
        for m in group:
            s=output[m]
            s.update(vs_fixed_pct=100*(s["net"]/output[f_ref]["net"]-1),
                     vs_control_pct=100*(s["net"]/output[c_ref]["net"]-1),
                     vs_fixed_ci=band(100*(draws[m]/draws[f_ref]-1)),
                     vs_control_ci=band(100*(draws[m]/draws[c_ref]-1)),
                     net_ci=band(draws[m]))
            s.update(vs_best_fixed_observed_pct=100*(s["net"]/output[best_fixed_observed]["net"]-1),
                     vs_best_control_observed_pct=100*(s["net"]/output[best_control_observed]["net"]-1))
            opportunity=output["Oracle"]["net"]-output[f_ref]["net"]
            s["oracle_capture"]=((s["net"]-output[f_ref]["net"])/opportunity if opportunity>0 else None)
            s["budget_ms"]=1000*(s["commit"]/output[c_ref]["net"]-s["base_ms"]/1000)
            s["remaining_budget_ms"]=s["budget_ms"]-s["overhead_ms"]
        results[g]=dict(best_fixed=f_ref,best_control=c_ref,best_fixed_observed=best_fixed_observed,
                        best_control_observed=best_control_observed,policies=output)
    return results


def make_policy(data,fit,profile,out):
    overhead=get_profile(profile)
    pred_path=fit/"oof.npz"
    with np.load(pred_path,allow_pickle=False) as p:
        predictions={m:p[m][0] for m in POLICIES}
    assert [r["prefix"] for r in data.meta]==[r["prefix"] for r in read(fit/"meta.json")]
    developments={}
    scopes={}
    gates={}
    for depths in SETS:
        label="/".join(map(str,depths))
        joined=cross_fit(data,predictions,overhead,depths)
        results=population(data,joined)
        developments[label]=results
        dev=data.role=="development"
        ckpt_models={}
        for g in GROUPS:
            same=dev&(data.group==g)
            z=data.cols
            conf=np.log(np.maximum(z["draft"][same,:,0],1e-30)).sum(-1)
            a,b=z["commit"][same].mean(-1),z["sec"][same].mean(-1)
            fit_gate,always=block_gate(conf,a,b)
            ckpt_models[g]=dict(cost=fit_cost(data,same),svip=svip_fit(z["svip_entropy"][same],a,b),
                                dloop=fit_gate,dloop_always=always)
        scopes[label]=ckpt_models
        gates[label]={g:max(READERS,key=lambda m:results[g]["policies"][m]["net"]) for g in results}
    # A reproducible gain on held-out development prompts can justify a real serving run.
    # The signed paired interval also accounts for the most competitive non-state option.
    primary="/".join(map(str,SETS[0]))
    flags={}
    for g,d in developments[primary].items():
        r=gates[primary][g]
        row=d["policies"][r]
        flags[g]=dict(reader=r,comparator=d["best_control"],net_gain_pct=row["vs_control_pct"],
                      paired_interval=row["vs_control_ci"],advance=row["vs_control_ci"][0]>0)
    conf=data.cols["draft"][:,:,0].astype(float).prod(axis=1)
    bins={g:np.unique(np.r_[0,np.quantile(conf[(data.group==g)&(data.role=="development")],
                                        np.linspace(0,1,7)[1:-1]),1.]).tolist() for g in GROUPS}
    write(out,dict(actions=[list(x) for x in SETS],training_seed=SEEDS[0],
        profile_sha256=file_hash(profile),fit_manifest_sha256=file_hash(fit/"frozen/manifest.json"),
        oof_sha256=file_hash(pred_path),independent_plan_sha256=file_hash(data.root/"added-test.json"),
        overhead_seconds=overhead,training_models=scopes,development_cv=developments,
        best_query=gates,online_gate=flags,confidence_bins=bins,
        cost_limitations="Branch timing includes original Graph families. Isolated predictor and scalar copy are charged; extra continuation-graph partition dispatch is not observed. Net is an optimistic bound for online."))


def evaluate(data,fit,out):
    policy=read(fit/"decision-freeze.json")
    assert file_hash(data.root/"added-test.json")==policy["independent_plan_sha256"]
    assert file_hash(fit/"frozen/manifest.json")==policy["fit_manifest_sha256"]
    with np.load(out/"independent.npz",allow_pickle=False) as p:
        predicted={}
        scope=data.role!="development"
        assert [data.meta[i]["prefix"] for i in np.flatnonzero(scope)]==[r["prefix"] for r in read(out/"meta.json")]
        for m in POLICIES:
            a=np.full((len(data.meta),7),np.nan)
            a[scope]=p[m][0]
            predicted[m]=a
    aggregate={}
    for depths in SETS:
        label="/".join(map(str,depths))
        aggregate[label]={}
        refs=policy["development_cv"][label]
        controls={g:d["best_control"] for g,d in refs.items()}
        fixed={g:d["best_fixed"] for g,d in refs.items()}
        for set_name in ("historical","test"):
            mask=data.role==set_name
            rows=apply_frozen(data,mask,predicted,policy["overhead_seconds"],policy["training_models"][label],depths)
            aggregate[label][set_name]=population(data,rows,fixed,controls)
            detail=[dict(group=g,method=m,prefix=data.meta[i]["prefix"],key=data.meta[i]["key"],
                         action=int(k),overhead_ms=float(o*1000))
                    for (g,m),rec in rows.items() for i,k,o in zip(rec["rows"],rec["action"],rec["overhead"],strict=True)]
            write(out/f"policy-{label.replace('/','_')}-{set_name}.json",detail)
    write(out/"throughput.json",aggregate)

def forecast_for_profile(data,fit):
    development=data.role=="development"
    write(fit/"benchmark-cost-models.json",
          {g:fit_cost(data,(data.group==g)&development) for g in GROUPS})
    plan=read(data.root/"original-plan.json")["prompts"]
    keys={min((p for p in plan if p["group"]==g),key=lambda p:p["archived_output_tokens"])["key"]
          for g in GROUPS}
    include=np.isin(data.key,list(keys))
    panels,context,_=prepare(data,development,Transform.from_file(fit/"transform.npz"))
    outputs={}
    for m in POLICIES:
        model,spec,seed=restore(fit/f"{m}-{SEEDS[0]}.pt","cpu")
        p=prediction(model,spec,data,panels,context,include,seed,"cpu")
        outputs[m]={f'{row["key"]}@{row["position"]}':values.tolist()
                    for row,values in zip(np.asarray(data.meta,dtype=object)[include],p,strict=True)}
    write(fit/"benchmark-cpu-reference.json",outputs)

def extra_pairs(data,role,fit,out):
    frozen=read(fit/"decision-freeze.json")
    main="3/4/5/6/7"
    overhead=frozen["overhead_seconds"]
    if role=="development":
        with np.load(fit/"oof.npz",allow_pickle=False) as predictions:
            inputs={m:predictions[m][0] for m in POLICIES}
        records=cross_fit(data,inputs,overhead,SETS[0])
    else:
        other=data.role!="development"
        with np.load(out/"independent.npz",allow_pickle=False) as predictions:
            inputs={m:np.full((len(data.meta),7),np.nan) for m in POLICIES}
            ids=[data.meta[j]["prefix"] for j in np.flatnonzero(other)]
            assert ids==[r["prefix"] for r in read(out/"meta.json")]
            for m in POLICIES:
                inputs[m][other]=predictions[m][0]
        records=apply_frozen(data,data.role==role,inputs,overhead,frozen["training_models"][main],SETS[0])
    result=[]
    timing_sensitivity={}
    for g in GROUPS:
        sample=records[g,"F"]["rows"]
        w=grouped_weights(data.key[sample],1200)
        chosen=frozen["best_query"][main][g]
        baselines=("C","F","N","Hibana","SVIP","DLoop-3/6",frozen["development_cv"][main][g]["best_fixed"])
        def use(m):
            entry=records[g,m]
            assert np.array_equal(sample,entry["rows"])
            n,t,_=chosen_measurements(data,entry)
            return n.mean(-1),t.mean(-1),entry["overhead"]
        for a in dict.fromkeys((chosen,"M","K")):
            n,t,p=use(a)
            for b in baselines:
                bn,bt,bp=use(b)
                control=bn.sum()/(bt+bp).sum()
                cand=n.sum()/(t+p).sum()
                boot=(w@n)/(w@(t+p))/((w@bn)/(w@(bt+bp)))
                budget=n.sum()/control-(t+p).sum()
                result.append(dict(group=g,role=role,reader=a,comparator=b,n=len(sample),
                    proposed_tok_s=float(cand),control_tok_s=float(control),gain_pct=float(100*(cand/control-1)),
                    gain95=band(100*(boot-1)),additional_budget_ms=float(budget/len(n)*1000)))
        timing_sensitivity[g]=held_timing_oracle(data.cols["commit"][sample],data.cols["sec"][sample],data.key[sample])
    write(out/f"pair-sensitivity-{role}.json",dict(pairs=result,held_timing_oracle=timing_sensitivity))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("forecast","freeze","evaluate","audit-development","audit-test"))
    p.add_argument("root",type=Path)
    p.add_argument("previous",type=Path)
    a=p.parse_args()
    fit=a.root/"fit"
    old=("archived","development")
    torch.set_num_threads(3)
    if a.action=="forecast":
        forecast_for_profile(Corpus(a.root,a.previous,old),fit/"frozen")
    elif a.action=="freeze":
        make_policy(Corpus(a.root,a.previous,old),fit,a.root/"gpu-cost.json",fit/"decision-freeze.json")
    elif a.action=="evaluate":
        evaluate(Corpus(a.root,a.previous,old+("test",)),fit,a.root/"independent")
    elif a.action=="audit-development":
        extra_pairs(Corpus(a.root,a.previous,old),"development",fit,fit)
    else:
        extra_pairs(Corpus(a.root,a.previous,old+("test",)),"test",fit,a.root/"independent")
