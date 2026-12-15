"""Development-only long horizon policies. Actions +k lock k, -b visit m+b."""
from dataclasses import dataclass,asdict
from hashlib import sha256
from time import perf_counter
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from fit_early import Linear,standard,fit,SEEDS
from signals import vector

def folds(keys,n=4,tag='control'):
    keys=np.asarray(keys)
    order=sorted(set(keys),key=lambda k:sha256((tag+':'+k).encode()).digest())
    di={k:i%n for i,k in enumerate(order)}
    return np.array([di[k] for k in keys])

def train_prob(x,y,seed):
    return {m:fit(vector(x[:,:m],'F'),y,seed).serialize() for m in range(1,y.shape[1])}

def predict(x,models):
    return {int(m):np.minimum.accumulate(Linear.restore(w).predict(vector(x[:,:int(m)],'F')),1)
            for m,w in models.items()}

def nested_predictions(ds,cap,seed,cache):
    x,y=ds['x'][:,:cap],ds['y'][:,:cap]
    keys=ds['key'];outer=folds(keys)
    cache.mkdir(parents=True,exist_ok=True)
    for held in [0,1,2,3,4]:
        train=outer!=held
        inner=folds(keys[train],tag='inner')
        digest=sha256(x.tobytes()+y.tobytes()+ds['prefix'].tobytes()+Path(__file__).read_bytes()).hexdigest()
        name=cache/f'K{cap}-{seed}-o{held}-{digest[:16]}.npz'
        if name.exists():
            with np.load(name,allow_pickle=False) as p: prob={int(k):p[k] for k in p.files}
        else:
            prob={m:np.zeros((len(x),cap),np.float32) for m in range(1,cap)}
            for inner_fold in range(4+int(held<4)):
                take=np.zeros(len(x),bool)
                if inner_fold==4:take=~train
                else:take[train]=inner==inner_fold
                tr=train&~take
                assert not set(keys[tr])&set(keys[take])
                result=predict(x[take],train_prob(x[tr],y[tr],seed))
                for m in prob:prob[m][take]=result[m]
            np.savez_compressed(name,**{str(k):v for k,v in prob.items()})
        yield held,train,prob

@dataclass(frozen=True)
class Model:
    kind:str='ridge'
    alpha:float=50.
    advantage:bool=False
    oof:bool=False
    rho_mode:str='fixed'
    cost:str='mean'
    steps:tuple=(1,2,3,4)
    free:bool=False
    lock:bool=True
    kmin:int=3

def transform(x,kind):
    if kind!='piece':return x
    return np.column_stack((x,np.maximum(0,x-.5),np.maximum(0,x+.5)))

def fit_value(x,y,model,seed):
    t0=perf_counter()
    mean,std=standard(x)
    z=Linear.design(x,mean,std).astype(np.float64)
    center=y.mean(0)
    weights=[];bias=[]
    if model.kind.startswith('mlp'):
        torch.manual_seed(seed)
        dims=[z.shape[1]]+list(map(int,model.kind[3:].split('x')))+[y.shape[1]]
        net=torch.nn.Sequential(*[p for j,(a,b) in enumerate(zip(dims,dims[1:])) for p in
                ([torch.nn.Linear(a,b),torch.nn.ReLU()] if j<len(dims)-2 else [torch.nn.Linear(a,b)])])
        opt=torch.optim.AdamW(net.parameters(),lr=.008,weight_decay=.03)
        xx=torch.tensor(z,dtype=torch.float32);yy=torch.tensor(y-center,dtype=torch.float32)
        for epoch in range(45):
            opt.zero_grad(set_to_none=True)
            loss=(net(xx)-yy).square().mean()
            loss.backward();opt.step()
        for layer in net:
            if isinstance(layer,torch.nn.Linear):
                weights.append(layer.weight.detach().numpy().T.astype(float))
                bias.append(layer.bias.detach().numpy().astype(float))
        bias[-1]+=center
    else:
        z=transform(z,model.kind)
        w=np.linalg.solve(z.T@z+np.eye(z.shape[1])*model.alpha,z.T@(y-center))
        weights.append(w);bias.append(center)
    return dict(mean=mean.tolist(),std=std.tolist(),kind=model.kind,W=[a.tolist() for a in weights],
        B=[a.tolist() for a in bias],n_param=sum(a.size for a in weights+bias),fit_seconds=perf_counter()-t0)

def estimate(x,head):
    z=transform(Linear.design(x,np.array(head['mean']),np.array(head['std'])),head['kind'])
    for j,(w,b) in enumerate(zip(head['W'],head['B'])):
        if j:z=np.maximum(z,0)
        z=z@np.array(w)+np.array(b)
    return z

def cost_params(t,ctx):
    avg=t.mean(0)
    center=ctx.mean();x=(ctx-center)/10000.
    return dict(mean=avg.tolist(),center=float(center),slope=(x@(t-avg)/max(1e-9,x@x)).tolist())

def price(book,ctx,mode):
    t=np.broadcast_to(np.array(book['mean']),(len(ctx),len(book['mean'])))
    if mode=='context':t=np.maximum(.001,t+np.outer((ctx-book['center'])/10000.,book['slope']))
    return t

def terminal(x,c,m,rho=None,lock=True,kmin=3):
    # Survival labels P(accepted >= j) already include all preceding positions.
    col=np.arange(max(kmin,m),x.shape[1]+1)
    if not lock:col=col[:1]
    y=1+np.cumsum(np.minimum.accumulate(x,axis=1),1)[:,col-1]
    val=y/c[:,col-1] if rho is None else y-rho*c[:,col-1]
    j=val.argmax(1)
    return col[j],val[np.arange(len(x)),j]

def evaluate(model,data,cfg,*,train,seed=446,heads=None,force=None):
    x,n,t,p,key,ctx=(data[f] for f in ('x','n','t','p','key','ctx'))
    N,M=n.shape;ii=np.arange(N);rho=cfg['rho']
    cost=price(cfg['price'],ctx,model.cost)
    fee=np.asarray(cfg['fee'])
    surcharge=np.zeros((M+1,M+1))
    if model.cost in ('pieces','segments'):
        surcharge=np.array(cfg['segments']['delta'])
        if model.cost=='segments':surcharge[2:]=np.triu(np.ones_like(surcharge)*cfg['segments']['segment_mean'],1)[2:]

    if train:heads={}
    buckets=folds(key,4,'inner-value')
    records={};advlog={}
    for m in range(M-1,0,-1):
        depth,score=terminal(p[m],cost+surcharge[m,1:],m,rho,model.lock,model.kmin)
        kk=depth.copy()
        cont=[b for b in model.steps if m+b<M]
        target=n[ii,kk-1]-rho*(t[ii,kk-1]+surcharge[m,kk])
        raw=target.copy();actual=raw.copy()
        path=np.zeros((N,M),np.int16)
        path[:,m]=kk
        charge=surcharge[m,kk].copy()
        if cont:
            features=vector(x[:,:m],'F')
            trainy=np.column_stack([records[m+b]['value']-rho*(surcharge[m,m+b]+(0 if model.free else fee[b])) for b in cont])
            if model.advantage:trainy=trainy-score[:,None]
            if train:heads[m]=fit_value(features,trainy,model,seed)
            pred=estimate(features,heads[m])
            if train and model.oof:
                for fold in range(4):
                    test=buckets==fold
                    if not test.any():continue
                    head=fit_value(features[~test],trainy[~test],model,seed)
                    pred[test]=estimate(features[test],head)
            relative=pred if model.advantage else pred-score[:,None]
            best=np.argmax(relative,1)
            incremental=relative[ii,best]
            choice=np.where(incremental>0,np.asarray(cont)[best],0)
            if force is not None:
                choice=force(m,depth,choice,cont)
            for j,b in enumerate(cont):
                mask=choice==b
                rec=records[m+b]
                kk[mask]=rec['k'][mask]
                target[mask]=rec['value'][mask]-rho*(surcharge[m,m+b]+(0 if model.free else fee[b]))
                charge[mask]=rec['charge'][mask]+fee[b]+surcharge[m,m+b]
                path[mask]=rec['path'][mask]
                path[mask,m]=-b
            if not train:
                for j,b in enumerate(cont):
                    rec=records[m+b]
                    advlog[m,b]=dict(paid=relative[:,j],free=relative[:,j]+rho*fee[b],
                        realized=rec['value']-rho*(fee[b]+surcharge[m,m+b])-raw,without_fee=rec['value']-rho*surcharge[m,m+b]-raw,
                        hindsight=(n[:,max(model.kmin-1,m+b-1):]-rho*(t[:,max(model.kmin-1,m+b-1):]+surcharge[m+b,max(model.kmin,m+b):])).max(1)-raw-rho*(fee[b]+surcharge[m,m+b]),
                        immediate=depth,chosen=choice==b)
        records[m]=dict(k=kk,value=target,charge=charge,path=path)
    result=records[1]
    result['charge']=result['charge']+fee[1]+cfg.get('split',0)
    result['voi']=advlog
    result['heads']=heads
    return result

def stats(row,d):
    k=row['k'];i=np.arange(len(k))
    n=d['n'][i,k-1];sec=d['t'][i,k-1]+row['charge']
    checks=np.count_nonzero(row['path'],axis=1)
    return dict(tok_s=float(n.sum()/sec.sum()),tokens=int(n.sum()),seconds=float(sec.sum()),
        avg_k=float(k.mean()),accept=float(n.mean()-1),commit=float(n.mean()),checks=float(checks.mean()),
        wasted=float((k+1-n).mean()),control_ms=float(row['charge'].mean()*1e3),
        interval=float(-row['path'][row['path']<0].mean()) if (row['path']<0).any() else None)

def train_policy(model,data,fee,seed,split=0.,max_iter=6,segments=None):
    cfg=dict(rho=float((data['n'][:,model.kmin-1:].sum(0)/data['t'][:,model.kmin-1:].sum(0)).max()),fee=list(fee),split=split,
             price=cost_params(data['t'],data['ctx']),model=asdict(model))
    if segments is not None:cfg["segments"]=segments
    log=[]
    iters={'fixed':1,'once':2,'dinkelbach':max_iter}[model.rho_mode]
    for i in range(iters):
        v=evaluate(model,data,cfg,train=True,seed=seed)
        stat=stats(v,data)
        rho=stat['tok_s']
        done=abs(rho-cfg['rho'])<.001
        log.append(dict(iteration=i,rho=cfg['rho'],realised=rho,avg_k=stat['avg_k'],checks=stat['checks'],
                   converged=done,estimate='grouped acceptance forecasts and '+('cross-fitted' if model.oof else 'fitted')+' continuation'))
        if done or i+1==iters:break
        cfg['rho']=rho
    cfg['heads']=v['heads']
    cfg['trajectory']=log
    return cfg
