"""Prompt-group training for causal observation lengths and trend controls."""

from argparse import ArgumentParser
from dataclasses import dataclass
from pathlib import Path
import fcntl

import numpy as np
import torch
from sklearn.decomposition import PCA

from corpus import Data
from plan import write
from prepare import file_hash, read
from signals import shuffled, vector


SEEDS=(446,953,2145)
CURVES=tuple((m,"base") for m in range(7))
DEVELOP=tuple((m,f) for m in range(1,7) for f in ("F","G","H"))
ABLATE=tuple((3,f) for f in ("A","B","C","D","E","I","shuffle"))
FAMILIES=CURVES+DEVELOP+ABLATE


def name(m,f):
    return f"{f}{m}"


def features(data,m,f,seed,train=None,pca=None):
    observed=data.c["s"][:,:m]
    if f=="shuffle":
        observed=shuffled(observed,seed)
    x=vector(observed,f,past=data.c["x"])
    if f!="I":
        return x,pca
    h=data.c["hidden"][:,:m]
    rows=np.flatnonzero(train)
    flat=h.reshape(-1,h.shape[-1]).astype(np.float32)
    if pca is None:
        include=(rows[:,None]*m+np.arange(m)).reshape(-1)
        fit=PCA(n_components=24,svd_solver="randomized",random_state=219).fit(flat[include])
        pca={"center":fit.mean_.tolist(),"basis":fit.components_.T.tolist()}
    center=np.asarray(pca["center"],np.float32)
    basis=np.asarray(pca["basis"],np.float32)
    v=((flat-center)@basis).reshape(len(h),-1)
    return np.column_stack((x,v)),pca


@dataclass
class Linear:
    mean: np.ndarray
    std: np.ndarray
    w: np.ndarray
    b: np.ndarray

    @staticmethod
    def design(x,mean,std):
        return np.clip((np.where(np.isfinite(x),x,mean)-mean)/std,-12.,12.)

    def predict(self,x):
        z=self.design(x,self.mean,self.std)@self.w+self.b
        return 1/(1+np.exp(-np.clip(z,-40,40)))

    def serialize(self):
        return {k:x.tolist() for k,x in vars(self).items()}

    @classmethod
    def restore(cls,state):
        return cls(**{k:np.asarray(state[k],np.float32) for k in ("mean","std","w","b")})


def standard(x):
    n=np.isfinite(x)
    safe=np.where(n,x,0.)
    count=n.sum(0).clip(1)
    mean=(safe.sum(0)/count).astype(np.float32)
    var=(np.where(n,(x-mean)**2,0.).sum(0)/count)**.5
    return mean,np.maximum(var,1e-5).astype(np.float32)


def fit(x,y,seed,epochs=31):
    """Small multi-output logistic probe with independent seeded minibatch updates."""
    mu,sc=standard(x)
    features=torch.from_numpy(Linear.design(x,mu,sc).astype(np.float32))
    labels=torch.as_tensor(y,dtype=torch.float32)
    torch.manual_seed(seed)
    net=torch.nn.Linear(features.shape[1],labels.shape[1])
    optimizer=torch.optim.AdamW(net.parameters(),lr=.017,weight_decay=.12)
    binary=torch.nn.BCEWithLogitsLoss()
    generator=torch.Generator().manual_seed(seed+911)
    for _ in range(epochs):
        for ix in torch.randperm(len(features),generator=generator).split(192):
            optimizer.zero_grad(set_to_none=True)
            value=binary(net(features[ix]),labels[ix])
            value.backward()
            optimizer.step()
    return Linear(mu,sc,net.weight.detach().numpy().T.copy(),net.bias.detach().numpy().copy())


def npz(path,**values):
    tmp=path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f,**values)
    tmp.replace(path)


def training(data,out,epochs):
    out.mkdir(exist_ok=True)
    sub=out/"fold-predictions"
    sub.mkdir(exist_ok=True)
    frozen=out/"frozen"
    frozen.mkdir(exist_ok=True)
    folds=list(data.folds())
    write(out/"folds.json",[dict(fold=f,training=sorted(set(data.key[t])),held=sorted(set(data.key[v])))
                           for f,t,v in folds])
    y=data.c["y"]
    msk=data.role=="development"
    scores={}
    for m,f in FAMILIES:
        key=name(m,f)
        prediction=np.full((len(SEEDS),len(y),7),np.nan,np.float32)
        for fold,train,valid in folds:
            p=sub/f"{key}-{fold}.npz"
            if p.exists():
                with np.load(p,allow_pickle=False) as cache:
                    assert np.array_equal(cache["hashes"],data.hash[valid])
                    prediction[:,valid]=cache["p"]
                continue
            batch=[]
            fit_prediction=None
            for seed in SEEDS:
                x,_=features(data,m,f,seed,train)
                model=fit(x[train],y[train],seed,epochs)
                batch.append(model.predict(x[valid]))
                if seed==SEEDS[0]:
                    fit_prediction=model.predict(x[train])
            prediction[:,valid]=np.stack(batch)
            npz(p,hashes=data.hash[valid],p=prediction[:,valid],
                fit_hashes=data.hash[train],fit_pred=fit_prediction)
        scores[key]=prediction
        # All production weights use development prompts. The independent
        # trajectories do not yet exist at this point.
        for seed in SEEDS:
            p=frozen/f"{key}-{seed}.json"
            if not p.exists():
                x,pca=features(data,m,f,seed,msk)
                model=fit(x[msk],y[msk],seed,epochs)
                write(p,dict(m=m,family=f,seed=seed,pca=pca,model=model.serialize(),
                             dimensions=model.w.shape[0],epochs=epochs))
        print("EARLY_FIT",key,int(msk.sum()),flush=True)
    npz(out/"out_of_fold.npz",prefixes=data.hash,**scores)
    write(out/"inventory.json",data.inventory())
    write(out/"meta.json",data.meta)
    write(frozen/"manifest.json",dict(prompts=sorted(set(data.key[msk])),
          weights={p.name:file_hash(p) for p in sorted(frozen.glob("*.json")) if p.name!="manifest.json"},
          training_seeds=list(SEEDS),epochs=epochs,test_plan_sha256=file_hash(out.parent/"new-test.json")))


def predict_held(data,fit_dir,out):
    freeze=read(fit_dir/"frozen/manifest.json")
    assert freeze["test_plan_sha256"]==file_hash(out.parent/"new-test.json")
    assert set(freeze["prompts"])==set(data.key[data.role=="development"])
    scope=data.role!="development"
    result={}
    for m,f in FAMILIES:
        key=name(m,f)
        score=[]
        for seed in SEEDS:
            fname=f"{key}-{seed}.json"
            path=fit_dir/"frozen"/fname
            assert freeze["weights"][fname]==file_hash(path)
            proc=read(path)
            x,_=features(data,m,f,seed,pca=proc["pca"])
            score.append(Linear.restore(proc["model"]).predict(x[scope]))
        result[key]=np.stack(score)
    npz(out/"independent.npz",prefixes=data.hash[scope],**result)
    write(out/"inventory.json",data.inventory())
    write(out/"audit.json",data.audit)
    write(out/"meta.json",data.meta)
    print("EARLY_PREDICT",scope.sum(),flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("fit","evaluate"))
    p.add_argument("root",type=Path)
    p.add_argument("archive",type=Path)
    p.add_argument("dense",type=Path)
    p.add_argument("--epochs",type=int,default=31)
    p.add_argument("--development-ready",action="store_true")
    p.add_argument("--historical-only",action="store_true")
    args=p.parse_args()
    torch.set_num_threads(3)
    fit_dir=args.root/"fit"
    if args.stage=="fit":
        assert not args.historical_only
        with (args.root/"ops"/"cpu-fitting.lock").open("wb") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            d=Data(args.root,args.archive,args.dense,False,allow_partial=args.development_ready)
            dev_prompts={k for k,v in d.prompts.items() if v["role"]=="development"}
            assert len(dev_prompts)==128 and dev_prompts==set(d.key[d.role=="development"])
            training(d,fit_dir,args.epochs)
    else:
        assert not args.development_ready
        d=Data(args.root,args.archive,args.dense,not args.historical_only)
        out=args.root/("historical" if args.historical_only else "analysis")
        out.mkdir(exist_ok=True)
        predict_held(d,fit_dir,out)
