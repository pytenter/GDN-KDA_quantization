"""Recompute predictive, calibration, causal control and matched-error statistics."""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.metrics import roc_auc_score
from tokenizers import Tokenizer

from analyze import auc_bootstrap, band, csv_write, grouped_weights, scores
from plan import write
from prepare import read
from reader_data import Corpus
from train_reader import METHODS, SEEDS


GROUPS=("speed8","speed32")
FIXED_BINS=np.array([0,.5,.7,.8,.9,.95,1.])
CONTRASTS=(*((m,"F") for m in "GHIJKLM"),("M","G"),("M","H"),("M","N"),
           ("M","O"),("M","P"),("K","J"),("K","G"))
LABELS=range(4,8)


def aligned(data,root):
    result={m:np.empty((len(SEEDS),len(data.meta),7),np.float32) for m in METHODS}
    assert len({x["prefix"] for x in data.meta})==len(data.meta)
    ids={x["prefix"]:i for i,x in enumerate(data.meta)}
    filled=set()
    for directory,name,take_dev in (("fit","oof",True),("independent","independent",False)):
        dataset=root/directory
        selected=[(j,ids[x["prefix"]]) for j,x in enumerate(read(dataset/"meta.json"))
                  if (x["role"]=="development")==take_dev]
        left,right=zip(*selected,strict=True)
        assert not (filled&set(right))
        filled.update(right)
        with np.load(dataset/f"{name}.npz",allow_pickle=False) as rows:
            for m in METHODS:
                result[m][:,right,:]=rows[m][:,left,:]
    assert len(filled)==len(data.meta)
    assert all(np.isfinite(x).all() for x in result.values())
    return result


def unit_ci(difference,weights):
    vv=np.asarray(difference)
    return band((weights@vv)/(weights.sum(axis=1)))


def metrics(data,prob):
    reports=[]
    contrast=[]
    conditional=[]
    freq=[]
    for role in ("development","historical","test"):
        for group in GROUPS:
            take=(data.group==group)&(data.role==role)
            yt=data.cols["survival"][take]
            w=grouped_weights(data.key[take],1000)
            draws={}
            cross={}
            for m,probs in prob.items():
                use=probs[:,take,:]
                p=use.mean(0)
                monotone=np.minimum.accumulate(p,axis=1)
                by_label=[]
                auc_samples=[]
                for i in LABELS:
                    j=i-1
                    actual=yt[:,j]
                    now=scores(actual,p[:,j])
                    auc=auc_bootstrap(actual,p[:,j],w)
                    auc_samples.append(auc)
                    seen=yt[:,j-1]>0
                    div=np.maximum(monotone[:,j-1],1e-7)
                    recovered=monotone[:,j]/div
                    c=scores(actual[seen],recovered[seen]) if seen.any() else {}
                    conditional.append(dict(role=role,group=group,method=m,label=i,observed=int(seen.sum()),
                         conditional_rate=float(actual[seen].mean()) if seen.any() else None,
                         predicted_conditional=float(recovered[seen].mean()) if seen.any() else None,
                         conditional_bce=c.get("logloss"),conditional_auroc=c.get("auroc")))
                    row=dict(role=role,group=group,method=m,label=i,**now,auc95=band(auc),
                             prompts=len(set(data.key[take])),
                             seed_auc=[scores(actual,one[:,j])["auroc"] for one in use])
                    reports.append(row)
                    by_label.append(row)
                draws[m]=np.mean(auc_samples,axis=0)
                auc_values=[r["auroc"] for r in by_label if r["auroc"] is not None]
                macro={k:float(np.mean([r[k] for r in by_label])) for k in ("auprc","brier","ece","logloss")}
                clipped=np.clip(p[:,3:],1e-7,1-1e-7)
                yy=yt[:,3:]
                errs=(clipped-yy)**2
                loss=-(yy*np.log(clipped)+(1-yy)*np.log1p(-clipped))
                cross[m]=(errs.mean(1),loss.mean(1))
                reports.append(dict(role=role,group=group,method=m,label="macro",
                                    auroc=float(np.mean(auc_values)),auc95=band(draws[m]),
                                    prompts=by_label[0]["prompts"],positive=int(yt[:,3:].sum()),n=len(yt),
                                    seed_auc=np.nanmean([[np.nan if v is None else v for v in r["seed_auc"]]
                                                         for r in by_label],axis=0).tolist(),**macro))
            for a,b in CONTRASTS:
                a_auc=next(x["auroc"] for x in reports if (x["role"],x["group"],x["method"],x["label"])==(role,group,a,"macro"))
                b_auc=next(x["auroc"] for x in reports if (x["role"],x["group"],x["method"],x["label"])==(role,group,b,"macro"))
                mu=draws[a]-draws[b]
                de=cross[a][0]-cross[b][0]
                dl=cross[a][1]-cross[b][1]
                contrast.append(dict(role=role,group=group,left=a,right=b,n=len(yt),auc=a_auc-b_auc,auc95=band(mu),
                                     brier=float(de.mean()),brier95=unit_ci(de,w),
                                     logloss=float(dl.mean()),logloss95=unit_ci(dl,w)))
            for j in range(7):
                obs=np.ones(len(yt),bool) if j==0 else yt[:,j-1]>0
                freq.append(dict(role=role,group=group,j=j+1,observed=int(obs.sum()),survived=int(yt[:,j].sum()),
                                 unconditional=float(yt[:,j].mean()),conditional=float(yt[obs,j].mean()) if obs.any() else None))
    return reports,contrast,conditional,freq


def safe_rate(n,d):
    return n/d if d else None


def conf_tables(data,prob,edges=None):
    true=data.cols["survival"]
    q=np.prod(data.cols["draft"][:,:,0].astype(float),axis=1)
    rows=[]
    groups={}
    for g in GROUPS:
        dev=(data.group==g)&(data.role=="development")
        bins=(np.unique(np.r_[0,np.quantile(q[dev],np.linspace(0,1,7)[1:-1]),1.])
              if edges is None else np.asarray(edges[g]))
        groups[g]=bins.tolist()
        for s,borders in (("fixed",FIXED_BINS),("dev_quantiles",bins)):
            slots=np.clip(np.searchsorted(borders,q,side="right")-1,0,len(borders)-2)
            for role in ("development","historical","test"):
                for b,(lo,hi) in enumerate(zip(borders,borders[1:])):
                    for scope in ("all_decisions","first_three_accepted"):
                        ix=(data.group==g)&(data.role==role)&(slots==b)
                        if scope=="first_three_accepted":
                            ix&=true[:,2]>0
                        if not ix.any():
                            continue
                        y=true[ix,3:]
                        for m in ("B","C","F","I","M"):
                            p=prob[m][:,ix,3:].mean(0)
                            for i in range(4):
                                yy=y[:,i]
                                pp=p[:,i]
                                total=int(len(yy))
                                pos=int(yy.sum())
                                fp=int(((pp>=.5)&(yy==0)).sum())
                                fn=int(((pp<.5)&(yy>0)).sum())
                                rows.append(dict(group=g,role=role,bins=s,bucket=b,lower=float(lo),upper=float(hi),
                                    scope=scope,method=m,label=i+4,n=total,prompts=len(set(data.key[ix])),
                                    confidence=float(q[ix].mean()),actual_gain=float(yy.mean()),
                                    predicted_gain=float(pp.mean()),actual_reject=float(1-yy.mean()),
                                    fp=fp,fn=fn,fpr=safe_rate(fp,total-pos),fnr=safe_rate(fn,pos),
                                    error_auroc=float(roc_auc_score(1-yy,1-pp)) if 0<pos<total else None,
                                    mean_entropy=float(data.cols["draft"][ix,:,3].mean())))
    return rows,groups,q


def matched_errors(data,prob,q):
    """Match opposite outcomes at similar causal inputs and bootstrap by prompt.

    Y4 is only interpreted as an immediate rejection when the first three
    candidates have all been accepted. That restriction is for analysis only.
    """
    z=data.cols
    x=np.column_stack((np.log(np.maximum(z["draft"][:,:,0],1e-30)),
                       z["draft"][:,:,2],z["draft"][:,:,3],z["context"][:,2],z["q"],
                       z["history"][:,7:19]))
    summaries=[]
    examples=[]
    for g in GROUPS:
        base=(data.group==g)&(data.role=="development")
        center=x[base].mean(0)
        spread=np.maximum(x[base].std(0),1e-3)
        scaled=np.clip((x-center)/spread,-8,8)
        for role in ("development","historical","test"):
            candidates=(data.group==g)&(data.role==role)&(q>=.9)&(z["survival"][:,2]>0)
            for j in LABELS:
                y=z["survival"][:,j-1]
                bad=np.flatnonzero(candidates&(y==0))
                good=np.flatnonzero(candidates&(y==1))
                distances=cdist(scaled[bad],scaled[good],"euclidean")/np.sqrt(x.shape[1])
                same=data.key[bad,None]==data.key[None,good]
                distances[same]=np.inf
                u=[]; v=[]; spent=[]
                for _ in range(min(len(bad),len(good))):
                    a,b=np.unravel_index(distances.argmin(),distances.shape)
                    d=distances[a,b]
                    if d>.6:
                        break
                    u.append(bad[a]); v.append(good[b]); spent.append(d)
                    distances[a,:]=np.inf
                    distances[:,b]=np.inf
                rec=dict(role=role,group=g,label=j,eligible=int(candidates.sum()),eligible_error=len(bad),
                         eligible_gain=len(good),n=len(u),caliper=.6,
                         median_distance=float(np.median(spent)) if spent else None)
                if u:
                    u,v=np.asarray(u),np.asarray(v)
                    w=grouped_weights(np.r_[data.key[u],data.key[v]],1000)
                    w=w[:,:len(u)]*w[:,len(u):]
                    values={}
                    for m in ("B","F","I","M"):
                        pred=prob[m].mean(0)
                        a,b=pred[u,j-1],pred[v,j-1]
                        ordered=(b>a).astype(float)+.5*(a==b)
                        brier=(a*a+(1-b)**2)/2
                        values[m]=(ordered,brier)
                    rank=values["M"][0]-values["F"][0]
                    native=values["I"][0]-values["F"][0]
                    calib=values["M"][1]-values["F"][1]
                    denom=w.sum(1)>0
                    rec.update(prompts=len(set(data.key[np.r_[u,v]])),b_rank=float(values["B"][0].mean()),
                               f_rank=float(values["F"][0].mean()),i_rank=float(values["I"][0].mean()),
                               m_rank=float(values["M"][0].mean()),native_rank_change=float(native.mean()),
                               native_rank95=unit_ci(native,w[denom]),
                               rank_change=float(rank.mean()),rank95=unit_ci(rank,w[denom]),
                               brier_change=float(calib.mean()),brier95=unit_ci(calib,w[denom]))
                    examples.extend(dict(group=g,role=role,label=j,error=data.meta[a]["prefix"],
                                         gain=data.meta[b]["prefix"],distance=float(d))
                                    for a,b,d in zip(u,v,spent,strict=True))
                summaries.append(rec)
    return summaries,examples


def cases(data,prob,q,root,archive):
    tok=Tokenizer.from_file(str(root/"model-meta/tokenizer.json"))
    test=data.role=="test"
    true=data.cols["survival"][:,3]>0
    f,m=[prob[x].mean(0)[:,3] for x in ("F","M")]
    candidates=test&(q>=.9)&(data.cols["survival"][:,2]>0)
    actions={(p["prefix"],p["method"]):p["action"] for p in
             read(root/"independent/policy-3_4_5_6_7-test.json") if p["method"] in ("F","M")}
    stop_extra=np.array([actions.get((row["prefix"],"F"),3)>=4 and actions.get((row["prefix"],"M"),3)==3
                         for row in data.meta])
    categories=(
        ("高置信且第四枚通过",candidates&true,q,None),
        ("高置信但第四枚被拒",candidates&~true,q,None),
        ("Reader 阻止第四枚误报",candidates&~true&(f>=.5)&(m<.5),f-m,candidates&~true&(f>m)),
        ("Reader 误拦可通过的第四枚",candidates&true&(f>=.5)&(m<.5),f-m,candidates&true&(f>m)),
    )
    result=[]
    taken=set()
    for title,mask,rank,backup in categories:
        used=np.isin(data.key,list(taken))
        choices=np.flatnonzero(mask&~used)
        if not len(choices):
            choices=np.flatnonzero(mask)
        if title.startswith("Reader") and np.any(stop_extra[choices]):
            choices=choices[stop_extra[choices]]
        fallback=False
        if not len(choices) and backup is not None:
            choices=np.flatnonzero(backup)
            fallback=True
        if not len(choices):
            result.append(dict(title=title,available=False))
            continue
        i=choices[rank[choices].argmax()]
        row=data.meta[i]
        key=row["key"]
        taken.add(key)
        pos=row["position"]
        origin="archived" if row["archived"] else ("test" if row["role"]=="test" else "development")
        source=root/"results"/origin
        tok_ids=read(source/"receipts"/f"{key}.json")["output_ids"]
        start=max(0,pos-46)
        path=(archive/"results/dense/prefixes"/f"{key}.json" if row["archived"] else source/"branches"/f"{key}.json")
        raw=next(p for p in read(path) if p["position"]==pos)
        branch=next(out for out in raw["rounds"] if out["k"]==7)
        ids=branch["candidates"][1:]
        commits=branch["raw_output"]
        pick_f,pick_m=(actions[row["prefix"],m] for m in ("F","M"))
        def kept(k):
            return next(len(out["output"]) for out in raw["rounds"] if out["k"]==k)
        result.append(dict(title=title,available=True,changed_class=not fallback,key=key,position=pos,
            prefix=row["prefix"],prompt_id=row["prompt_id"],group=row["group"],text_before=tok.decode(tok_ids[start:pos],False),
            candidates=[dict(position=j+1,id=int(t),text=tok.decode([int(t)],False)) for j,t in enumerate(ids)],
            k7_commits=commits,commit_text=tok.decode(commits,False),p123=data.cols["draft"][i,:,0].tolist(),
            joint=float(q[i]),f4=float(f[i]),m4=float(m[i]),accepted=int(branch["accepted"]),y4=bool(true[i]),
            f_action=pick_f,m_action=pick_m,f_commit=kept(pick_f),m_commit=kept(pick_m)))
    return result


def main(root,previous):
    data=Corpus(root,previous,("archived","development","test"))
    prob=aligned(data,root)
    out=root/"analysis"
    out.mkdir(exist_ok=True)
    report,contrasts,conditional,acceptance=metrics(data,prob)
    frozen=read(root/"fit/decision-freeze.json")
    conf,edges,q=conf_tables(data,prob,frozen.get("confidence_bins"))
    matches,pairs=matched_errors(data,prob,q)
    inventory=[
        dict(stage=r,group=g,collected=len([i for i in data.audit if i["role"]==r and i["group"]==g]),
             usable=int(((data.role==r)&(data.group==g)).sum()),usable_prompts=len(set(data.key[(data.role==r)&(data.group==g)])),
             failures=dict(Counter(reason for pt in data.audit if pt["role"]==r and pt["group"]==g
                 for reason in ("unstable","nonnested","reference_disagreement","nonmonotonic","eos_branch","boundary") if pt[reason])))
        for r in ("development","historical","test") for g in GROUPS]
    for path,table in (("scores",report),("contrasts",contrasts),("conditional",conditional),("observed-survival",acceptance),
                       ("confidence",conf),("matched",matches),("matched-pairs",pairs),("inventory",inventory)):
        write(out/f"{path}.json",table)
        if table:
            csv_write(out/f"{path}.csv",table)
    write(out/"high-confidence-examples.json",cases(data,prob,q,root,previous))
    write(out/"bin-edges.json",edges)
    temp=out/"predictions.jsonl.tmp"
    with temp.open("w") as f:
        for i,ident in enumerate(data.meta):
            rec=dict(**ident,joint_confidence=float(q[i]),
                raw_true_survival=data.cols["survival"][i].tolist(),
                predictions={m:val[:,i].tolist() for m,val in prob.items()})
            f.write(json.dumps(rec,allow_nan=False,separators=(",",":"))+"\n")
    temp.replace(out/"predictions.jsonl")
    print("READER_ANALYSIS",len(data.audit),len(data.meta),out,flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("previous",type=Path)
    a=p.parse_args()
    main(a.root,a.previous)
