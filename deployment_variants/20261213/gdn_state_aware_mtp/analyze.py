"""Prompt-disjoint predictive tests and causal counterfactual policy replay."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from pathlib import Path
import warnings

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from dataset import load
from plan import write
from policies import DEPTHS, curvek, h_targets, hibana, survival, svip


GROUPS = ("speed8","speed32")
BASE = ("base","history","conf","entropy","margin","hidden")
WITHOUT_STATE = ("history","conf","entropy","margin","hidden")
PANELS = {
    "上下文位置": ("base",),
    "历史接受反馈": ("history",),
    "MTP Confidence": ("conf",),
    "MTP Entropy": ("entropy",),
    "MTP Top-8 近似熵": ("entropy8",),
    "MTP Margin": ("margin",),
    "Target Hidden State": ("hidden",),
    "Target Hidden 原始线性": ("hidden_raw",),
    "Attention统计": ("attention",),
    "GDN Gate": ("gate",),
    "GDN更新残差": ("residual",),
    "GDN完整状态变化": ("exact",),
    "GDN低成本统计": ("cheap",),
    "GDN全层环记录": ("ring",),
    "GDN四层环统计": ("cheap4_layers",),
    "GDN四层环均值": ("cheap4",),
    "ReplaySSM运行时": ("runtime",),
    "历史反馈+MTP": ("history","conf","entropy","margin"),
    "历史反馈+MTP+Target Hidden": WITHOUT_STATE,
    "历史反馈+MTP+Target Hidden+GDN": WITHOUT_STATE+("cheap",),
    "常规+Attention": BASE+("attention",),
    "常规+GDN同环四层": BASE+("cheap4",),
    "常规+GDN同环四层分层": BASE+("cheap4_layers",),
    "常规+GDN完整": BASE+("exact","residual"),
    "常规+原始Hidden": ("base","history","conf","entropy","margin","hidden_raw"),
    "常规+原始Hidden+GDN": ("base","history","conf","entropy","margin","hidden_raw","cheap"),
    "全部可在线获取特征": BASE+("attention","cheap","runtime"),
    "常规": BASE,
    "严格轮前无MTP": ("base","history","hidden"),
    "严格轮前无MTP+GDN": ("base","history","hidden","cheap"),
    "常规+GDN": BASE+("cheap",),
}


def csv_write(path,rows):
    if rows:
        fields = list(dict.fromkeys(k for r in rows for k in r))
        with path.open("w",newline="") as f:
            writer = csv.DictWriter(f,fields)
            writer.writeheader()
            writer.writerows(rows)


def per_layer(x):
    return np.concatenate((x.mean(axis=2),x.std(axis=2),x.max(axis=2)),axis=-1)


def flat(x):
    return x.reshape(len(x),-1)


def dense_blocks(data):
    exact,cheap,qkv = (data[k] for k in ("exact","cheap","qkv"))
    return dict(
        base=data["base"],history=data["history"],runtime=data["runtime"],
        attention=flat(data["attention"]),gate=flat(per_layer(cheap[...,:2])),
        residual=flat(per_layer(exact[...,5:8])),
        exact=np.column_stack((flat(per_layer(exact[...,:5])),flat(data["trend"]))),
        cheap=flat(per_layer(np.concatenate((cheap,qkv,data.get("qkv_delta",np.zeros_like(qkv))),axis=-1))),
        ring=flat(per_layer(cheap)),
        cheap4=data["cheap4"].mean(axis=(1,2)),
        cheap4_layers=flat(per_layer(data["cheap4"])),
        hidden_stats=np.column_stack((data["hidden_stats"],flat(data["hidden_layers"]),data["target_logits"][:,:6])),
    )


def mtp_blocks(mtp,upto):
    v = mtp[:,:upto]
    conf = np.log(np.maximum(v[:,:,:2],1e-30))
    prob = v[:,:,0]
    h = v[:,:,3]
    h8 = v[:,:,5]
    return dict(
        conf=np.column_stack((flat(conf),conf[:,:,0].sum(axis=1),prob.min(axis=1),
                             prob.mean(axis=1),np.diff(prob,axis=1))),
        entropy=np.column_stack((h,h.mean(axis=1),h.max(axis=1),np.diff(h,axis=1))),
        entropy8=np.column_stack((h8,h8.mean(axis=1),h8.max(axis=1),np.diff(h8,axis=1))),
        margin=np.column_stack((v[:,:,2],v[:,:,2].min(axis=1),v[:,:,2].mean(axis=1))),
    )


def stratified_folds(meta,interior):
    key = np.array([m["key"] for m in meta])
    role = np.array([m["role"] for m in meta])
    groups = np.array([m["group"] for m in meta])
    fold = np.full(len(meta),-1,int)
    for g in GROUPS:
        seq = sorted(set(key[(groups==g)&(role=="development")]),
                     key=lambda k:sha256(("gdn-grouped-state-v1:"+k).encode()).digest())
        for i,k in enumerate(seq):
            fold[key==k] = i%4
    for i in range(4):
        test = interior & (fold==i)
        train = interior & (fold>=0) & (fold!=i)
        if test.any() and train.any():
            yield f"fold{i}",train,test
    if np.any(interior & (role=="holdout")):
        yield "independent",interior & (role=="development"),interior & (role=="holdout")


def normalized(block, train):
    x = np.asarray(block,dtype=np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",category=RuntimeWarning)
        impute = np.nanmedian(np.where(np.isfinite(x[train]),x[train],np.nan),axis=0)
    impute = np.nan_to_num(impute)
    x = np.where(np.isfinite(x),x,impute)
    transform = StandardScaler().fit(x[train])
    return np.clip(transform.transform(x),-10,10)


def predict(x,y,train,test):
    if np.unique(y[train]).size == 1:
        return np.full(test.sum(),(y[train].sum()+.5)/(train.sum()+1))
    model = LogisticRegression(C=.06,max_iter=400,solver="lbfgs")
    model.fit(x[train],y[train])
    return model.predict_proba(x[test])[:,1]


def grouped_weights(keys,n=800):
    _,ids = np.unique(keys,return_inverse=True)
    unit = int(ids.max()+1)
    rng = np.random.default_rng(20261213)
    return rng.multinomial(unit,np.ones(unit)/unit,size=n)[:,ids]


def auc_bootstrap(y,p,weights):
    rank = np.argsort(p,kind="stable")
    starts = np.r_[0,np.flatnonzero(np.diff(p[rank])!=0)+1]
    labels = y[rank]
    ordered = weights[:,rank]
    pos = np.add.reduceat(ordered*labels,starts,axis=1)
    neg = np.add.reduceat(ordered*(1-labels),starts,axis=1)
    denom = pos.sum(axis=1)*neg.sum(axis=1)
    nom = (pos*(neg.cumsum(axis=1)-neg*.5)).sum(axis=1)
    return np.divide(nom,denom,out=np.full(len(nom),np.nan),where=denom>0)


def band(x):
    x = np.asarray(x)
    vals = x[np.isfinite(x)]
    return [float(t) for t in np.quantile(vals,[.025,.975])] if len(vals) else [None,None]


def scores(y,p):
    p = np.clip(p,1e-7,1-1e-7)
    buckets = (p*10).astype(int)
    ece = 0.0
    for b in np.unique(buckets):
        m = buckets==b
        ece += m.mean()*abs(p[m].mean()-y[m].mean())
    return dict(
        auroc=float(roc_auc_score(y,p)) if np.unique(y).size>1 else None,
        auprc=float(average_precision_score(y,p)),brier=float(np.mean((p-y)**2)),
        ece=float(ece),logloss=float(-np.mean(y*np.log(p)+(1-y)*np.log1p(-p))),
        n=len(y),positive=int(y.sum()),
    )


def cost_model(sec):
    times = sec.mean(axis=0)
    slope,intercept = np.polyfit(np.arange(2,7),times,1)
    return times,max(float(slope/max(float(intercept),0.001)),0.0)


def ratio(tokens,seconds,picks):
    ii = np.arange(len(picks))
    return tokens[ii,picks-3].sum()/seconds[ii,picks-3].sum()


def oracle(token,sec):
    r = np.max(token.sum(axis=0)/sec.sum(axis=0))
    for _ in range(60):
        selected = (token-r*sec).argmax(axis=1)+3
        updated = ratio(token,sec,selected)
        if abs(updated-r)<1e-9:
            return selected,updated
        r = updated
    raise RuntimeError("oracle ratio did not converge")


def request_oracle(token,sec,keys):
    unique,inverse = np.unique(keys,return_inverse=True)
    a = np.zeros((len(unique),5))
    b = np.zeros_like(a)
    np.add.at(a,inverse,token)
    np.add.at(b,inverse,sec)
    return oracle(a,b)[0][inverse]


def held_timing_oracle(actual,seconds,keys):
    """Use two timing repeats to choose actions and score on the third."""
    ret = []
    for repeat in range(seconds.shape[-1]):
        keep = np.arange(seconds.shape[-1])!=repeat
        train_cost = seconds[...,keep].mean(-1)
        train_count = actual[...,keep].mean(-1)
        test_count,test_cost = actual[...,repeat],seconds[...,repeat]
        fixed = (train_count.sum(0)/train_cost.sum(0)).argmax()+3
        pick_round = oracle(train_count,train_cost)[0]
        pick_request = request_oracle(train_count,train_cost,keys)
        a = ratio(test_count,test_cost,np.full(len(actual),fixed))
        b = ratio(test_count,test_cost,pick_request)
        c = ratio(test_count,test_cost,pick_round)
        ret.append(dict(repeat=repeat,k=int(fixed),fixed=float(a),
                        request=float(b),round=float(c),round_gain_pct=float(100*(c/a-1))))
    return ret


def svip_fit(h,token,sec):
    candidates = np.unique(np.r_[0,np.sqrt(np.quantile(np.maximum(0,h[:,2:6]),np.linspace(0,1,41))),30])
    def evaluate(t):
        ks = np.array([svip(row,t) for row in h])
        return ratio(token,sec,ks)
    return float(max(candidates,key=evaluate))


def mechanism_choices(data,scope,eval_mask,token,sec):
    cost,c = cost_model(sec[scope])
    y = data["y"][scope]
    survived = np.r_[len(y),y[:,:6].sum(axis=0)]
    prior = (y.sum(axis=0)+.5)/(survived+1)
    h = svip_fit(data["mtp"][scope,:,3],token[scope],sec[scope])
    h_approx = svip_fit(data["mtp"][scope,:,5],token[scope],sec[scope])
    ix = np.flatnonzero(eval_mask)
    choices = {
        "Hibana-style EMA":[hibana(data["q"][i],c) for i in ix],
        "EMA+实测成本":[DEPTHS[int(np.argmax(np.asarray(h_targets(data["q"][i]))/cost))] for i in ix],
        "SVIP-style":[svip(data["mtp"][i,:,3],h) for i in ix],
        "SVIP-top8":[svip(data["mtp"][i,:,5],h_approx) for i in ix],
        "AMTP-style":[survival(data["history_success"][i],data["history_tested"][i],prior,cost) for i in ix],
        "CurveK-style":[curvek(None if data["curve"][i]<0 else data["curve"][i],cost) for i in ix],
    }
    return choices,dict(cost=cost.tolist(),c=c,svip_h=h,svip_top8_h=h_approx,
                        prior=prior.tolist(),ref_rate=float(token[scope,2].sum()/sec[scope,2].sum()))


def analyze(root,phase):
    meta,data = load(root,phase)
    n = len(meta)
    out = root/f"analysis-{phase}"
    out.mkdir(exist_ok=True)
    csv_write(out/"prefixes.csv",[dict(**{k:v for k,v in m.items() if k!="nested"},
      nested_all=all(m["nested"]),**{f"Y{j}":int(data["y"][i,j-1]) for j in range(4,8)})
      for i,m in enumerate(meta)])
    interior = np.array([not m["region"].startswith("edge") for m in meta])
    stable = np.array([m["stable"] for m in meta])
    nested = np.array([m["nested"] for m in meta])
    valid = interior & stable & nested.all(axis=1)
    keys = np.array([m["key"] for m in meta])
    groups = np.array([m["group"] for m in meta])
    roles = np.array([m["role"] for m in meta])
    y = data["y"]
    token,sec = data["actual"].mean(-1),data["seconds"].mean(-1)
    ref_token = data["reference"].mean(-1)
    common = dense_blocks(data)
    matrices = {}
    for decision in ("pre","intra"):
        for j in range(1,8):
            upto = 1 if decision=="pre" else max(1,j-1)
            matrices[decision,j] = mtp_blocks(data["mtp"],upto)
    preds = np.full((2,len(PANELS),n,7),np.nan)
    layer_pred = np.full((24,n,3),np.nan)
    chosen_layer_pred = np.full((n,3),np.nan)
    head_pred = np.full((n,3),np.nan)
    layer_formula = per_layer(data["exact"][...,:5])
    head_formula = flat(data["exact"][...,3])
    chosen_heads = []
    blocks = list(PANELS)
    choices = defaultdict(lambda:np.full(n,-1,int))
    configs = {}
    folds = []
    for fold,train,test in stratified_folds(meta,valid):
        folds.append(dict(fold=fold,train=sorted(set(keys[train])),test=sorted(set(keys[test])),
                          train_samples=int(train.sum()),test_samples=int(test.sum())))
        scaled = {name:normalized(value,train) for name,value in common.items()}
        raw = data["target_hidden"].astype(np.float32)
        pca = PCA(n_components=min(32,int(train.sum())-1),svd_solver="randomized",random_state=421)
        projection = pca.fit(raw[train]).transform(raw)
        scaled["hidden"] = np.column_stack((scaled.pop("hidden_stats"),normalized(projection,train)))
        scaled["hidden_raw"] = normalized(raw,train)
        for d,decision in enumerate(("pre","intra")):
            for j in range(1,8):
                if j<4:
                    panels = ("常规","常规+GDN","常规+GDN同环四层")
                else:
                    panels = blocks
                curr = {name:normalized(value,train) for name,value in matrices[decision,j].items()}
                for name in panels:
                    x = np.column_stack([curr[b] if b in curr else scaled[b] for b in PANELS[name]])
                    preds[d,blocks.index(name),test,j-1] = predict(x,y[:,j-1],train,test)
        layer_x = [normalized(layer_formula[:,layer,:],train) for layer in range(24)]
        for j in range(5,8):
            for layer in range(24):
                layer_pred[layer,test,j-5] = predict(layer_x[layer],y[:,j-1],train,test)
            centered = head_formula[train]-head_formula[train].mean(axis=0)
            labels = y[train,j-1]-y[train,j-1].mean()
            assoc = np.abs(labels@centered)/(np.sqrt(np.square(centered).sum(axis=0))+1e-12)
            index = int(np.argmax(assoc))
            choice = int(np.argmax([np.abs(labels@x[train]).max() for x in layer_x]))
            chosen_layer_pred[test,j-5] = layer_pred[choice,test,j-5]
            head_pred[test,j-5] = predict(normalized(head_formula[:,index:index+1],train),
                                            y[:,j-1],train,test)
            chosen_heads.append(dict(fold=fold,j=j,layer=index//32,value_head=index%32,
                                     selected_layer=choice))
        for g in GROUPS:
            tr,te = train&(groups==g),test&(groups==g)
            if not te.any() or not tr.any():
                continue
            baselines,cfg = mechanism_choices(data,tr,te,ref_token,sec)
            for name,row in baselines.items():
                choices[name][te] = row
            for key in np.unique(keys[te]):
                configs[key] = dict(**cfg,fold=fold,group=g)
            cost = np.array(cfg["cost"])
            rho = cfg["ref_rate"]
            for name in ("常规","常规+GDN","常规+GDN同环四层"):
                pi = blocks.index(name)
                pp = np.minimum.accumulate(preds[0,pi,te],axis=-1)
                choices[f"轮前 {name}"][te] = ((1+pp.cumsum(axis=-1)[:,2:])/cost).argmax(axis=1)+3
                probabilities = preds[1,pi,te,3:]
                buy = probabilities > rho*np.diff(cost)
                choices[f"轮内 {name}"][te] = np.cumprod(buy,axis=1).sum(axis=1)+3
        print("ANALYSIS_FOLD",fold,int(train.sum()),int(test.sum()),flush=True)
    tested = np.isfinite(preds[0,0,:,3])
    write(out/"folds.json",folds)
    write(out/"tuning.json",configs)
    write(out/"head_selection.json",chosen_heads)
    perf,comparisons,layers,replay,surv_table = [],[],[],[],[]
    matched_replay,timing_checks,branch_checks,overhead,marginal,edge_cost = [],[],[],[],[],[]
    predictions = []
    replay_decisions = []
    for g in GROUPS:
        for role in ("development","holdout"):
            m = (groups==g)&(roles==role)&valid&tested
            if not m.any():
                continue
            w = grouped_weights(keys[m])
            for d,decision in enumerate(("pre","intra")):
                for j in range(4,8):
                    boot = {}
                    for pi,name in enumerate(blocks):
                        p = preds[d,pi,m,j-1]
                        yy = y[m,j-1]
                        row = scores(yy,p)
                        boot[name] = auc_bootstrap(yy,p,w)
                        lo,hi = band(boot[name])
                        perf.append(dict(group=g,role=role,decision=decision,j=j,panel=name,
                                         auroc_lo=lo,auroc_hi=hi,**row))
                        for i,prob in zip(np.flatnonzero(m),p):
                            predictions.append(dict(prefix_hash=meta[i]["prefix_hash"],prompt=keys[i],
                                group=g,role=role,decision=decision,j=j,panel=name,y=int(y[i,j-1]),p=float(prob)))
                    for before,after in (
                        ("历史反馈+MTP+Target Hidden","历史反馈+MTP+Target Hidden+GDN"),
                        ("常规","常规+GDN"),("常规","常规+GDN同环四层"),("常规","常规+GDN完整"),
                        ("常规","常规+GDN同环四层分层"),
                        ("常规","常规+Attention"),
                        ("常规+原始Hidden","常规+原始Hidden+GDN"),
                        ("严格轮前无MTP","严格轮前无MTP+GDN"),
                    ):
                        diff = boot[after]-boot[before]
                        aa = scores(y[m,j-1],preds[d,blocks.index(after),m,j-1])["auroc"]
                        bb = scores(y[m,j-1],preds[d,blocks.index(before),m,j-1])["auroc"]
                        lo,hi=band(diff)
                        comparisons.append(dict(group=g,role=role,decision=decision,j=j,
                            before=before,after=after,delta=(aa-bb if aa is not None and bb is not None else None),
                            lo=lo,hi=hi))
            for j in range(5,8):
                results = [*enumerate(layer_pred[:,m,j-5]),("train-selected layer",chosen_layer_pred[m,j-5]),
                           ("train-selected head",head_pred[m,j-5])]
                for layer,p in results:
                    layers.append(dict(group=g,role=role,j=j,layer=layer,**scores(y[m,j-1],p)))
            for j in range(1,8):
                accepted = np.array([x["raw_accepted"]>=j for x in meta])[m]
                prev = np.array([x["raw_accepted"]>=j-1 for x in meta])[m]
                surv_table.append(dict(group=g,role=role,j=j,accepted=int(accepted.sum()),total=int(m.sum()),
                    conditional_denominator=int(prev.sum()),p=float(accepted.mean()),
                    p_cond=float(accepted.sum()/prev.sum()) if prev.any() else None))
                if j>=4:
                    actual_delta=token[m,j-3]-token[m,j-4]
                    marginal.append(dict(group=g,role=role,j=j,n=int(m.sum()),
                        ref_extra=int(y[m,j-1].sum()),actual_more=int((actual_delta>0).sum()),
                        actual_less=int((actual_delta<0).sum()),actual_delta=float(actual_delta.mean()),
                        extra_ms=float(1000*(sec[m,j-3]-sec[m,j-4]).mean())))
            options = {**{f"Fixed k={k}":np.full(m.sum(),k) for k in DEPTHS},
                       **{name:v[m] for name,v in choices.items()}}
            options["Per-request Oracle"] = request_oracle(token[m],sec[m],keys[m])
            options["Per-round Oracle"] = oracle(token[m],sec[m])[0]
            base_rates = token[m,2].sum()/sec[m,2].sum()
            best_fixed_rates = token[m].sum(axis=0)/sec[m].sum(axis=0)
            best_fixed = int(best_fixed_rates.argmax())+3
            ii = np.arange(m.sum())
            base_boot = (w@token[m,2])/(w@sec[m,2])
            concordant=data["same"][m]
            for row in held_timing_oracle(data["actual"][m],data["seconds"][m],keys[m]):
                timing_checks.append(dict(group=g,role=role,**row))
            eval_set=(groups==g)&(roles==role)&interior
            edges=(groups==g)&(roles==role)&~interior
            for k in DEPTHS:
                j=k-3
                branch_checks.append(dict(group=g,role=role,k=k,n=int(eval_set.sum()),
                    actual_ref_counts_equal=int((data["actual"][eval_set,j]==data["reference"][eval_set,j]).sum()),
                    actual_ref_tokens_equal=int(data["branch_same"][eval_set,j].sum()),
                    total_timings=int(data["actual"][eval_set,j].size)))
                if edges.any():
                    edge_cost.append(dict(group=g,role=role,k=k,prefixes=int(edges.sum()),
                        tok_s=float(token[edges,j].sum()/sec[edges,j].sum()),
                        committed=float(token[edges,j].mean()),
                        ref_tok_s=float(ref_token[edges,j].sum()/sec[edges,j].sum())))
            for name,picks in options.items():
                assert np.all((picks>=3)&(picks<=7)), (g,role,name)
                v = token[m][ii,picks-3]
                t = sec[m][ii,picks-3]
                sampled = (w@v)/(w@t)
                lo,hi = band(100*(sampled/base_boot-1))
                replay.append(dict(
                    group=g,role=role,method=name,prefixes=int(m.sum()),prompts=len(set(keys[m])),
                    tok_s=float(v.sum()/t.sum()),ref_tok_s=float(ratio(ref_token[m],sec[m],picks)),
                    vs_fixed5=float(100*(v.sum()/t.sum()/base_rates-1)),lo=lo,hi=hi,seconds=float(t.sum()),
                    best_fixed=best_fixed,vs_best_fixed=float(100*(v.sum()/t.sum()/best_fixed_rates.max()-1)),
                    effective_tokens=float(v.sum()),depths={int(k):v for k,v in Counter(picks).items()},
                ))
                if concordant.any():
                    matched_replay.append(dict(group=g,role=role,method=name,
                        prefixes=int(concordant.sum()),prompts=len(set(keys[m][concordant])),
                        tok_s=float(v[concordant].sum()/t[concordant].sum()),
                        vs_fixed5=float(100*((v[concordant].sum()/t[concordant].sum())
                            /(token[m,2][concordant].sum()/sec[m,2][concordant].sum())-1))))
                if name.startswith(("轮前 常规+GDN","轮内 常规+GDN")):
                    ordinary=options[name.split(" 常规+")[0]+" 常规"]
                    base_v,base_t=token[m][ii,ordinary-3],sec[m][ii,ordinary-3]
                    allowance=1000*((w@v)/(w@base_v)*(w@base_t)-(w@t))/w.sum(axis=1)
                    raw_budget=1000*(v.sum()/base_v.sum()*base_t.sum()-t.sum())/len(t)
                    field=3 if name.endswith("同环四层") else None
                    actual_overhead=data["cost"][m,field] if field is not None else None
                    overhead.append(dict(group=g,role=role,method=name,
                        break_even_ms=float(raw_budget),band_ms=band(allowance),
                        measured_mean_ms=float(actual_overhead.mean()) if field is not None else None,
                        charged_tok_s=float(v.sum()/(t.sum()+actual_overhead.sum()/1000))
                        if field is not None else None))
                for i,k in zip(np.flatnonzero(m),picks):
                    replay_decisions.append(dict(**meta[i],method=name,k=int(k)))
    csv_write(out/"prediction_metrics.csv",perf)
    csv_write(out/"incremental_ci.csv",comparisons)
    csv_write(out/"predictions.csv",predictions)
    csv_write(out/"layers.csv",layers)
    csv_write(out/"survival.csv",surv_table)
    csv_write(out/"marginal.csv",marginal)
    csv_write(out/"edge_fixed.csv",edge_cost)
    csv_write(out/"replay.csv",replay)
    csv_write(out/"replay_agreeing.csv",matched_replay)
    csv_write(out/"oracle_retest.csv",timing_checks)
    csv_write(out/"actual_vs_reference.csv",branch_checks)
    csv_write(out/"state_cost_budget.csv",overhead)
    csv_write(out/"decisions.csv",replay_decisions)
    costs = {g:np.percentile(data["cost"][groups==g],[10,50,90],axis=0).tolist() for g in GROUPS if np.any(groups==g)}
    result = dict(prefixes=n,interior=int(interior.sum()),paired_labels=int(valid.sum()),
        tested=int(tested.sum()),nonnested=int((interior & ~nested.all(axis=1)).sum()),
        real_round_timings=int(data["actual"].size),same_as_reference=int(data["same"].sum()),
        auxiliary_costs=costs,metrics=perf,incremental=comparisons,replay=replay,
        agreeing_replay=matched_replay,oracle_retest=timing_checks,actual_vs_reference=branch_checks,
        state_cost_budget=overhead,marginal=marginal,edge_fixed=edge_cost,
        validation=[dict(group=g,role=r,prompts=len(set(keys[(groups==g)&(roles==r)])),
            prefixes=int(((groups==g)&(roles==r)).sum())) for g in GROUPS for r in ("development","holdout")])
    write(out/"analysis.json",result)
    print("ANALYSIS_COMPLETE",n,int(valid.sum()),flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--phase",default="dense")
    a=p.parse_args()
    analyze(a.root,a.phase)
