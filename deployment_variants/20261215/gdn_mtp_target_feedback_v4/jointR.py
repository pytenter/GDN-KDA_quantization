"""One shared length distribution per deployment. All labels end at L>=15."""
import numpy as np,torch
from torch import nn
from pathlib import Path
from prepare import *
from historyR import columns
from hashlib import sha256
from statistics import median
def panel_folds(d):
    who={}
    for group in DATASETS:
        keys=sorted(set(d['key'][d['group']==group]),key=lambda x:sha256(('v4-446:'+str(x)).encode()).digest())
        who.update({k:i%4 for i,k in enumerate(keys)})
    return np.array([who[k] for k in d['key']])
def prices(g,excluded=(),fee=None):
    # Hold out the old clock measurements of this fold's own prompt IDs as well.
    import graph_costs
    with np.load('v3/analysis/dev.npz') as ds:
        i=(ds['group']==g)&~np.isin(ds['key'],list(excluded))
        t=ds['t'][i];n=ds['n'][i];ctx=ds['ctx'][i].astype(float)
    raw=read(Path('v3/results/cost1/costs')/(g+'.json'))
    if fee is None:fee=median(v['host_s'] for v in raw['checks'] if v['b']==1)
    q=graph_costs.prices(raw)
    # Split each full segment at successive observations. T(15) includes only fourteen decisions.
    # delta[m][k] = t(1,m)+t(m,k)-t(1,k). For all splits use nested delta[m][m+1].
    extra=np.array([sum(q['delta'][m][m+1] for m in range(2,k))+min(k,14)*fee for k in range(1,16)])
    center=ctx.mean();x=(ctx-center)/10000
    return dict(rho=float((n.sum(0)/t.sum(0)).max()),mean=t.mean(0).tolist(),center=float(center),
          slope=((x@t)/(x@x+5.)).tolist(),extra=extra.tolist(),fee=fee,source=len(t))
def charge(cost,ctx,context=True):
    t=np.broadcast_to(np.asarray(cost['mean']),(len(ctx),15)).copy()
    if context:t+=((ctx[:,None]-cost['center'])/10000)*np.asarray(cost['slope'])
    return t+np.array(cost['extra'])
def costs(d,tr,ctx=True,fee=None):
    rate=np.zeros((len(tr),1));T=np.zeros((len(tr),15));book={}
    for g in DATASETS:
        j=d['group']==g;c=prices(g,d['key'][~tr],fee);book[g]=c
        rate[j]=c['rho'];T[j]=charge(c,d['ctx'][j],ctx)
    return rate,T,book
def feature(d,variant):
    h=d['H'];c=d['F']
    if variant=='width':
        # Parameter matched expansion without target feedback
        base=c
        return np.tile(base,(1,1,24))[:,:,:len(columns('H'))].copy()
    if False:
        return np.concatenate((c,np.broadcast_to(h[:,None,:],(*c.shape[:2],h.shape[1])),d['proj'][:,:14]),2)[:,:,columns(variant)]
    return np.concatenate((c,np.broadcast_to(h[:,None,:],(*c.shape[:2],h.shape[1]))),2)[:,:,columns(variant)]
def shuffled(d,fold):
    rng=np.random.default_rng(714)
    out=np.arange(len(fold))
    for g in DATASETS:
        for f in range(4):
            i=np.flatnonzero((fold==f)&(d['group']==g));keys=np.unique(d['key'][i]);rng.shuffle(keys)
            for j,key in enumerate(keys):
                dest=i[d['key'][i]==key]
                if len(keys)>1:out[dest]=rng.choice(i[d['key'][i]==keys[(j+1)%len(keys)]],size=len(dest))
    return {**d,'H':d['H'][out]}
def pmf(z,arch):
    if arch=='hazard':
        s=z.sigmoid().cumprod(-1)
    elif arch=='logit':
        s=z.sigmoid().cummin(-1).values
    else:return z.softmax(-1)
    return torch.cat([1-s[...,:1],s[...,:-1]-s[...,1:],s[...,-1:]],-1)
def survival(p):
    return p[...,1:].flip(-1).cumsum(-1).flip(-1)
def net(arch,width):
    hidden={'mlp':[32],'mlp2':[32,32],'hazard':[32]}.get(arch,[])
    layers=[]
    for w in hidden:layers.extend([nn.Linear(width,w),nn.ReLU()]);width=w
    return nn.Sequential(*layers,nn.Linear(width,15 if arch in ('logit','hazard') else 16))
def training(x,L,mask,arch,loss,U,actual,cv_gain=None,epochs=24):
    torch.manual_seed(446);N=len(x)
    # loss never sees held out rows
    xx=torch.as_tensor(x[mask].copy(),dtype=torch.float);y=torch.as_tensor(L[mask],dtype=torch.long)
    mu=xx.mean((0,1));sd=xx.std((0,1)).clamp_min(.025)
    xx=((xx-mu)/sd).clamp(-8,8)
    model=net(arch,xx.shape[-1])
    opt=torch.optim.AdamW(model.parameters(),lr=.009 if arch in ('logit','multi') else .004,weight_decay=.008)
    ids=torch.arange(14);horizon=torch.arange(15)
    valid=horizon[None,:]>=ids[:,None]
    truth=torch.as_tensor(U[mask],dtype=torch.float)
    paired=torch.tensor(actual[mask],dtype=torch.float)
    if cv_gain is not None:gg=torch.as_tensor(cv_gain[mask],dtype=torch.float)
    for epoch in range(epochs):
        for ix in torch.randperm(len(xx)).split(128):
            opt.zero_grad(set_to_none=True);z=model(xx[ix]);p=pmf(z,arch);s=survival(p)
            if arch=='logit':
                ce=nn.functional.binary_cross_entropy_with_logits(z,(y[ix,None,None]>horizon).float().expand_as(z),reduction='none').mean(2)
            else:ce=-p.gather(2,y[ix,None,None].expand(-1,14,1)).squeeze(2).clamp_min(1e-8).log()
            if loss=='risk':
                ce=ce+.65*nn.functional.binary_cross_entropy(s[:,ids,ids].clamp(1e-6,.999999),(y[ix,None]>ids).float(),reduction='none')
            if loss=='long':
                j=[7,11,14];ce=ce+.9*nn.functional.binary_cross_entropy(s[:,:,j].clamp(1e-6,.999999),(y[ix,None,None]>horizon[j]).float().expand(-1,14,3),reduction='none').mean(2)
            if loss in ('regret','policy'):
                # Regret weights only use real all-k timings; gain is continuation under a cross-fitted policy.
                g=gg[ix];real=paired[ix,None];mag=g.abs().clamp_max(6.)
                if loss=='regret':
                    stopreg=(truth[ix].flip(1).cummax(1).values.flip(1)-truth[ix])[:,:14]
                    ce=ce*(1+real*.35*(mag+stopreg.clamp_max(6.)))
                else:
                    step=s[:,ids,ids+1]-(truth[ix,:-1]-truth[ix,1:]+(y[ix,None]>ids+1).float())
                    ce=ce+.45*real*mag*nn.functional.binary_cross_entropy_with_logits(step*5,(g>0).float(),reduction='none')
            ce.mean().backward();opt.step()
    layers=[[a.weight.detach().T.tolist(),a.bias.detach().tolist()] for a in model if isinstance(a,nn.Linear)]
    return dict(arch=arch,mu=mu.tolist(),sd=sd.tolist(),layers=layers)
def bind(model,device):
    f=lambda v:torch.as_tensor(v,device=device,dtype=torch.float)
    return f(model['mu']),f(model['sd']),[(f(w),f(b)) for w,b in model['layers']]
def predict(x,params,arch):
    mu,sd,layers=params;v=((x-mu)/sd).clamp(-8,8)
    for i,(w,b) in enumerate(layers):v=(v.relu() if i else v)@w+b
    return pmf(v,arch)
def decisions(p,cost,rho,rule='look',edge=0.):
    s=np.cumsum(p[:,:,1:][:,:,::-1],2)[:,:,::-1];m=np.arange(14)
    tail=s.cumsum(2)-rho[:,None,:]*cost[:,None,:]
    if rule=='threshold':return s[:,m,m]>edge
    if rule=='myopic':return s[:,m,m+1]-rho*np.diff(cost,axis=1)>edge
    assert rule=='look'
    return np.where(np.arange(15)>m[:,None],tail,-1e6).max(2)-tail[:,m,m]>edge
def select(a):return np.concatenate([~a,np.ones((len(a),1),bool)],1).argmax(1)
def continuation(a,U):
    # value of trying just one more and then following held-out predictions. No oracle tail.
    prev=U[:,-1];gain=np.empty_like(U[:,:14])
    for m in range(13,-1,-1):
        gain[:,m]=prev-U[:,m];prev=np.where(a[:,m],prev,U[:,m])
    return gain
