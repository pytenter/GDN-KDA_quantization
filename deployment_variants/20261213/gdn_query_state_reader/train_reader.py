"""Grouped model selection followed by an immutable independent evaluation."""

from argparse import ArgumentParser
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from models import Estimator, Spec, Transform, fit, permutation, prediction, prepare, restore, save_estimator, size
from plan import write
from prepare import file_hash, read
from reader_data import Corpus


SEEDS=(446,953,2145)
METHODS=tuple("ABCDEFGHIJKLMNOP")+("D_full","E_full")


def select_heads(data,coarse,train):
    x=coarse[train].astype(np.float64)
    y=data.cols["survival"][train,3:].astype(np.float64)
    conf=data.cols["draft"][train,:,:4].reshape(len(y),-1).astype(np.float64)
    conf=(conf-conf.mean(0))/np.maximum(1e-6,conf.std(0))
    conf=np.column_stack((conf,np.ones(len(y))))
    beta=np.linalg.solve(conf.T@conf+np.eye(conf.shape[-1])*10,conf.T@y)
    residual=y-conf@beta
    z=x.reshape(len(y),-1)
    z=(z-z.mean(0))/np.maximum(1e-6,z.std(0))
    res_scale=np.maximum(1e-6,residual.std(0))
    align=np.abs((z.T@residual)/len(y)/res_scale)
    score=align.reshape(x.shape[1],x.shape[2],x.shape[3],4).max(2).mean(-1)
    nlayer=score.shape[0]
    head_order=np.argsort(-score,axis=1,kind="stable")
    value=np.take_along_axis(score,head_order[:,:8],axis=1).mean(1)
    best=int(value.argmax())
    layouts={}
    locations=dict(shallow=2,middle=nlayer//2-1,deep=nlayer-4,last=nlayer-1)
    for label,l in locations.items():
        layouts[label]=tuple((l,int(h)) for h in head_order[l,:4])
    for n in (1,2,4,8):
        layouts[f"best{n}"]=tuple((best,int(h)) for h in head_order[best,:n])
    for copies in (2,4):
        layers=np.linspace(2,nlayer-1,copies,dtype=int)
        layouts[f"uniform{copies}"]=tuple((int(l),int(h)) for l in layers for h in head_order[l,:4//copies])
    layouts["all24"]=tuple((l,int(head_order[l,0])) for l in range(nlayer))
    return layouts,score


def macro(data,selection,prob):
    y=data.cols["survival"][selection,3:]
    return float(np.mean([
        roc_auc_score(y[g==name,j],prob[g==name,j+3])
        for g in (data.group[selection],) for name in ("speed8","speed32") if np.any(g==name)
        for j in range(4) if len(np.unique(y[g==name,j]))==2
    ]))


def specs_for_scan(width,depth):
    ranked=(4,8,16,32)
    candidates=[Spec("M",width,depth,rank) for rank in ranked]
    candidates.extend(Spec("M",width,depth,8,norm) for norm in ("raw","rms"))
    candidates.extend(Spec("M",width,depth,8,"scale",layout) for layout in (
        "shallow","middle","deep","last","uniform2","uniform4","all24","best1","best2","best8"))
    return candidates


def spec_key(s):
    return f"{s.method}-w{s.width}-d{s.depth}-r{s.rank}-{s.layout}-{s.norm}"


def archive_npz(path,**arrays):
    temp=path.with_suffix(".tmp")
    with temp.open("wb") as f:
        np.savez(f,**arrays)
    temp.replace(path)


def calibrate(data,out,device,epochs):
    coarse=data.coarse()
    folds=[]
    for fold,train,valid in data.folds():
        panels,inputs,trans=prepare(data,train)
        layouts,score=select_heads(data,coarse,train)
        folds.append(dict(name=fold,train=train,valid=valid,panels=panels,inputs=inputs,layouts=layouts,
                          scores=score,transform=trans))
    write(out/"folds.json",[
        dict(fold=f["name"],train=sorted(set(data.key[f["train"]])),validation=sorted(set(data.key[f["valid"]])),
             layouts=f["layouts"],head_score=f["scores"].tolist()) for f in folds
    ])
    archive_npz(out/"train_selection_inputs.npz",groups=data.group,role=data.role,keys=data.key,
                prefixes=np.asarray([r["prefix"] for r in data.meta]),survival=data.cols["survival"])

    scan=[]
    scan_dir=out/"screen"
    scan_dir.mkdir(exist_ok=True)

    def screen(s):
        key=spec_key(s)
        path=scan_dir/f"{key}.json"
        if path.exists():
            return read(path)
        rows=[]
        for fold in folds:
            train,valid,panels,inputs=map(fold.get,("train","valid","panels","inputs"))
            spec=replace(s,pairs=fold["layouts"][s.layout]) if s.method=="M" else s
            model=fit(spec,data,panels,inputs,train,SEEDS[0],device,epochs)
            pred=prediction(model,spec,data,panels,inputs,valid,SEEDS[0],device)
            y=data.cols["survival"][valid,3:]
            q=pred[:,3:]
            rows.append(dict(fold=fold["name"],macro=macro(data,valid,pred),params=size(model),
                brier=float(np.mean((q-y)**2)),heads=len(spec.pairs)))
        metrics=dict(key=key,spec=asdict(s),folds=rows,macro=float(np.mean([r["macro"] for r in rows])),
                     brier=float(np.mean([r["brier"] for r in rows])),
                     params=float(np.mean([r["params"] for r in rows])),heads=rows[0]["heads"])
        write(path,metrics)
        print("READER_SCAN",key,round(metrics["macro"],5),round(metrics["brier"],5),flush=True)
        return metrics

    sizes=[Spec("F",depth=0),*[Spec("F",w,d) for w in (32,64,128) for d in (1,2)]]
    scan.extend(screen(spec) for spec in sizes)
    nominal=max(scan,key=lambda r:(r["macro"],-r["brier"]))
    width,depth=nominal["spec"]["width"],nominal["spec"]["depth"]
    readers=[screen(spec) for spec in specs_for_scan(width,depth)]
    scan.extend(readers)
    peak=max(r["macro"] for r in readers)
    best=min((r for r in readers if r["macro"]>=peak-.0005),
             key=lambda r:(r["heads"],r["spec"]["rank"],r["brier"],-r["macro"]))
    write(out/"screen.json",dict(rows=scan,base=nominal["spec"],reader=best["spec"],
                               seeds=list(SEEDS),screen_seed=SEEDS[0],epochs=epochs))
    return folds,coarse,nominal["spec"],best["spec"]


def chosen_spec(method,base,selected,layouts,panels,inputs):
    if method in "HIJKLMOP":
        spec=replace(Spec(**selected),method=method,pairs=layouts[selected["layout"]])
        return spec
    if method=="N":
        reader=replace(Spec(**selected),pairs=layouts[selected["layout"]])
        n=size(Estimator(reader,panels["F"].shape[-1],inputs["joint"].shape[-1],SEEDS[0]))
        d=panels["F"].shape[-1]
        # Single hidden layer with the nearest trainable parameter count.
        width=max(1,round((n-7)/(d+8)))
        return Spec(method,width=width,depth=1)
    if method in ("D_full","E_full"):
        return Spec(method,depth=0)
    return replace(Spec(**base),method=method)


def fit_all(data,out,device,epochs):
    folds,coarse,base,chosen=calibrate(data,out,device,epochs)
    checkpoints=out/"fold-predictions"
    checkpoints.mkdir(exist_ok=True)
    oof={m:np.full((len(SEEDS),len(data.meta),7),np.nan,np.float32) for m in METHODS}
    summaries=[]
    for fold in folds:
        tr,va,panels,inputs,layouts=map(fold.get,("train","valid","panels","inputs","layouts"))
        for method in METHODS:
            spec=chosen_spec(method,base,chosen,layouts,panels,inputs)
            path=checkpoints/f"{fold['name']}-{method}.npz"
            if path.exists():
                with np.load(path,allow_pickle=False) as arr:
                    pred,num=arr["p"],int(arr["params"])
                    assert np.array_equal(arr["rows"],np.flatnonzero(va))
            else:
                predictions=[]
                for seed in SEEDS:
                    model=fit(spec,data,panels,inputs,tr,seed,device,epochs)
                    predictions.append(prediction(model,spec,data,panels,inputs,va,seed,device))
                pred,num=np.stack(predictions),size(model)
                archive_npz(path,p=pred,params=num,rows=np.flatnonzero(va))
            oof[method][:,va]=pred
            summaries.append(dict(fold=fold["name"],spec=asdict(spec),params=num,
                                   macro=macro(data,va,pred.mean(0))))
            print("READER_FIT",fold["name"],method,round(summaries[-1]["macro"],5),flush=True)

    development=data.role=="development"
    x=out/"frozen"
    x.mkdir(exist_ok=True)
    panels,inp,prep=prepare(data,development)
    prep.save(x/"transform.npz")
    layouts,headscore=select_heads(data,coarse,development)
    ablation_dir=x/"ablation"
    ablation_dir.mkdir(exist_ok=True)
    final={}
    for method in METHODS:
        spec=chosen_spec(method,base,chosen,layouts,panels,inp)
        paths=[]
        for seed in SEEDS:
            path=x/f"{method}-{seed}.pt"
            if not path.exists():
                model=fit(spec,data,panels,inp,development,seed,device,epochs)
                save_estimator(path,model,spec,panels,inp,seed)
            paths.append(dict(name=path.name,sha256=file_hash(path)))
        model,_,_=restore(x/paths[0]["name"],device)
        final[method]=dict(spec=asdict(spec),weights=paths,params=size(model))
        print("READER_FROZEN",method,final[method]["params"],flush=True)
    ablation={}
    for spec in specs_for_scan(base["width"],base["depth"]):
        key=spec_key(spec)
        spec=replace(spec,pairs=layouts[spec.layout])
        path=ablation_dir/f"{key}.pt"
        if not path.exists():
            model=fit(spec,data,panels,inp,development,SEEDS[0],device,epochs)
            save_estimator(path,model,spec,panels,inp,SEEDS[0])
        model,_,_=restore(path,device)
        ablation[key]=dict(path=f"ablation/{path.name}",sha256=file_hash(path),spec=asdict(spec),params=size(model))
        print("READER_PROFILE_MODEL",key,flush=True)
    archive_npz(out/"oof.npz",**oof)
    write(out/"meta.json",data.meta)
    write(out/"audit.json",dict(per_prefix=data.audit,counts=dict(data.audit_counts),
                               valid=len(data.meta),all=len(data.audit)))
    write(out/"summary.json",summaries)
    write(x/"manifest.json",dict(decision_after_drafts=3,backbone_frozen=True,train=sorted(set(data.key[development])),
          inputs_sha256=file_hash(out/"train_selection_inputs.npz"),basis_sha256=file_hash(data.root/"basis.npz"),
          transformation_sha256=file_hash(x/"transform.npz"),head_score=headscore.tolist(),
          layout_candidates=layouts,probe_checkpoints=final,ablation_checkpoints=ablation,
          epochs=epochs,training_seeds=SEEDS))


def evaluate(data,fit_dir,out,device):
    frozen=fit_dir/"frozen"
    assert file_hash(frozen/"transform.npz")==read(frozen/"manifest.json")["transformation_sha256"]
    manifest=read(frozen/"manifest.json")
    train=np.isin(data.key,manifest["train"])
    assert np.array_equal(data.role=="development",train)
    scope=~train
    panels,inputs,_=prepare(data,train,Transform.from_file(frozen/"transform.npz"))
    scores={}
    for method,record in manifest["probe_checkpoints"].items():
        saved=[]
        for info in record["weights"]:
            path=frozen/info["name"]
            assert file_hash(path)==info["sha256"]
            model,spec,seed=restore(path,device)
            saved.append(prediction(model,spec,data,panels,inputs,scope,seed,device))
        scores[method]=np.stack(saved)
        print("READER_INDEPENDENT",method,scope.sum(),flush=True)
    archive_npz(out/"independent.npz",**scores)
    write(out/"meta.json",[r for i,r in enumerate(data.meta) if scope[i]])
    write(out/"audit.json",dict(per_prefix=data.audit,counts=dict(data.audit_counts),
                               valid=len(data.meta),all=len(data.audit)))
    shuffle=[]
    length=np.expm1(data.cols["context"][:,2].astype(float))
    for seed in SEEDS:
        shuffled=permutation(data,scope,seed+509)
        for group in ("speed8","speed32"):
            for role in ("historical","test"):
                ix=(data.group==group)&(data.role==role)
                different=length[shuffled[ix]]-length[ix]
                shuffle.append(dict(seed=seed,group=group,role=role,pairs=int(ix.sum()),
                    different_prompt=int((data.key[shuffled[ix]]!=data.key[ix]).sum()),
                    median_absolute_token_gap=float(np.median(np.abs(different))),
                    p95_absolute_token_gap=float(np.quantile(np.abs(different),.95))))
    write(out/"shuffle-audit.json",shuffle)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("fit","evaluate"))
    p.add_argument("root",type=Path)
    p.add_argument("previous",type=Path)
    p.add_argument("--device",default="cpu")
    p.add_argument("--epochs",type=int,default=24)
    a=p.parse_args()
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    split=("archived","development")
    fitdir=a.root/"fit"
    fitdir.mkdir(exist_ok=True)
    if a.action=="fit":
        fit_all(Corpus(a.root,a.previous,split),fitdir,a.device,a.epochs)
    else:
        out=a.root/"independent"
        out.mkdir(exist_ok=True)
        evaluate(Corpus(a.root,a.previous,split+("test",)),fitdir,out,a.device)
