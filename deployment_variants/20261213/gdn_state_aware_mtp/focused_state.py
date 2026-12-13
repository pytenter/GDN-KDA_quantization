"""Check whether a training-selected GDN layer or head adds usable signal."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA

from analyze import (BASE, GROUPS, auc_bootstrap, band, cost_model, csv_write,
                     dense_blocks, grouped_weights, mtp_blocks, normalized, per_layer,
                     predict, scores, stratified_folds)
from dataset import load
from plan import write
from prepare import read


PANELS=("conventional","ring_layer","ring_head","ring_both","logical_both")


def run(root):
    meta,d=load(root,"dense")
    prior=read(root/"analysis-dense/head_selection.json")
    selections={(x["fold"],x["j"]):x for x in prior}
    use=np.array([not r["region"].startswith("edge") and r["stable"] and all(r["nested"]) for r in meta])
    keys=np.array([r["key"] for r in meta])
    groups=np.array([r["group"] for r in meta])
    roles=np.array([r["role"] for r in meta])
    exact,ring,stable=d["exact"],d["cheap"],dense_blocks(d)
    relative=exact[...,3].reshape(len(meta),-1)
    layer_exact=per_layer(exact[...,:5])
    layer_ring=per_layer(ring)
    actual,delay=d["actual"].mean(-1),d["seconds"].mean(-1)
    ref=d["reference"].mean(-1)
    y=d["y"]

    pred=np.full((2,len(PANELS),len(meta),7),np.nan)
    depths=np.full((2,len(PANELS),len(meta)),-1,int)
    audit=[]
    for fold,train,test in stratified_folds(meta,use):
        raw=d["target_hidden"].astype(np.float32)
        pca=PCA(n_components=32,svd_solver="randomized",random_state=421)
        embedded=pca.fit(raw[train]).transform(raw)
        hidden=np.column_stack((normalized(stable["hidden_stats"],train),normalized(embedded,train)))
        base={k:normalized(stable[k],train) for k in ("base","history")}
        base["hidden"]=hidden
        centered=relative[train]-relative[train].mean(0)
        layers=[normalized(layer_exact[:,i,:],train) for i in range(24)]
        for j in range(1,8):
            saved=selections.get((fold,j))
            if saved:
                layer,head_layer,head=(saved[k] for k in ("selected_layer","layer","value_head"))
            else:
                labels=y[train,j-1]-y[train,j-1].mean()
                association=np.abs(labels@centered)/(np.sqrt(np.square(centered).sum(0))+1e-12)
                head_layer,head=divmod(int(association.argmax()),32)
                layer=int(np.argmax([np.abs(labels@x[train]).max() for x in layers]))
            audit.append(dict(fold=fold,j=j,layer=layer,head_layer=head_layer,head=head))
            layer_x=normalized(layer_ring[:,layer,:],train)
            head_x=normalized(ring[:,head_layer,head,:],train)
            logical=np.column_stack((layers[layer],normalized(exact[:,head_layer,head,:5],train)))
            for t in range(2):
                upto=1 if t==0 else max(1,j-1)
                inputs={**base,**{k:normalized(x,train) for k,x in mtp_blocks(d["mtp"],upto).items()}}
                panel=np.column_stack([inputs[x] for x in BASE])
                for u,x in enumerate((panel,np.column_stack((panel,layer_x)),np.column_stack((panel,head_x)),
                                      np.column_stack((panel,layer_x,head_x)),np.column_stack((panel,logical)))):
                    pred[t,u,test,j-1]=predict(x,y[:,j-1],train,test)
        for group in GROUPS:
            tr,te=train&(groups==group),test&(groups==group)
            cost,_=cost_model(delay[tr])
            target_rate=ref[tr,2].sum()/delay[tr,2].sum()
            pre=np.minimum.accumulate(pred[0][:,te],axis=-1)
            depths[0][:,te]=((1+pre.cumsum(-1)[...,2:])/cost).argmax(-1)+3
            intra=pred[1][:,te,3:]
            depths[1][:,te]=np.cumprod(intra>target_rate*np.diff(cost),axis=-1).sum(-1)+3
        print("FOCUSED_FOLD",fold,int(train.sum()),int(test.sum()),flush=True)

    comparisons=[]
    timing=[]
    for group in GROUPS:
        for role in ("development","holdout"):
            m=use&(groups==group)&(roles==role)
            weights=grouped_weights(keys[m])
            for t,label in enumerate(("pre","intra")):
                for j in range(4,8):
                    yy=y[m,j-1]
                    base_pred=pred[t,0,m,j-1]
                    base_auc=scores(yy,base_pred)["auroc"]
                    base_draws=auc_bootstrap(yy,base_pred,weights)
                    for i,name in enumerate(PANELS):
                        p=pred[t,i,m,j-1]
                        metrics=scores(yy,p)
                        lo,hi=band(auc_bootstrap(yy,p,weights)-base_draws)
                        comparisons.append(dict(group=group,role=role,decision=label,j=j,panel=name,
                            auc_delta=metrics["auroc"]-base_auc,delta_lo=lo,delta_hi=hi,**metrics))
                ii=np.arange(m.sum())
                base_pick=depths[t,0,m]-3
                b_n,b_t=actual[m][ii,base_pick],delay[m][ii,base_pick]
                for i,name in enumerate(PANELS):
                    pick=depths[t,i,m]-3
                    n,duration=actual[m][ii,pick],delay[m][ii,pick]
                    ratio=n.sum()/duration.sum()
                    base_rate=b_n.sum()/b_t.sum()
                    boot=100*((weights@n)/(weights@duration)/(weights@b_n)*(weights@b_t)-1)
                    lo,hi=band(boot)
                    timing.append(dict(group=group,role=role,decision=label,panel=name,n=int(m.sum()),
                        tok_s=float(ratio),gain_pct=float(100*(ratio/base_rate-1)),lo=lo,hi=hi,
                        spare_ms=float(1000*(n.sum()/base_rate-duration.sum())/m.sum())))

    out=root/"analysis-focused-state"
    out.mkdir(exist_ok=True)
    csv_write(out/"metrics.csv",comparisons)
    csv_write(out/"replay.csv",timing)
    write(out/"summary.json",dict(training_only_selections=audit,ablation=comparisons,replay=timing))
    print("FOCUSED_COMPLETE",len(meta),int(use.sum()),flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    a=p.parse_args()
    run(a.root)
