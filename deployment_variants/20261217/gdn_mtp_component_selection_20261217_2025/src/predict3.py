"""Observation-causal features, conditional survival and direct token-value heads."""
import numpy as np
import torch
from signals import vector
from fit_early import fit
from utility_models import folds
from pathlib import Path
from plan import write
from prepare import read
from scan_analysis import csvout
import os,sys,time,json

H=15
GROUPS=('speed8','speed32')
CANDIDATES=[('logit','F1'),('hazard','F1'),('hazard','F12'),('hazard','F14'),('hazard','F124'),('mlp32','F12'),('mlp32x32','F12'),('direct','F12'),('weighted','F12'),('logit','F12')]
def features(s,ctx,code,book):
    # Deliberately do not read top8-only columns 5 and 7.
    m=s.shape[1]
    z=[vector(s,'F',array=torch)]
    p,e,v=s[:,:,0],s[:,:,4],s[:,:,3].clamp(0,40)
    if '2' in code:
        a=p.mean(1)
        z.append(torch.stack([s[:,:,6].clamp(-30,0).sum(1),p.amin(1),a,e.amax(1),e.mean(1),v.amin(1),
                         p[:,-1]-(p[:,:-1].mean(1) if m>1 else a),((p-a[:,None])**2).mean(1),
                         (p.flip(1)>.90).float().cumprod(1).sum(1),a*0+m],1))
    if '4' in code:
        c=ctx.reshape(-1,1)/1e4
        z.extend([c,c*0+m,book[0:1,:]+c*book[1:2,:]])
    return torch.cat(z,1)
def tensor(x):return torch.as_tensor(x,dtype=torch.float32)
def trained(X,Y,method,seed,price):
    if method=='logit':
        z=fit(X.numpy(),Y.numpy(),seed).serialize()
        return dict(mu=z['mean'],sd=z['std'],layers=[[z['w'],z['b']]])
    torch.manual_seed(seed)
    mu=X.mean(0);sd=X.std(0,unbiased=False).clamp_min(1e-4)
    sd=torch.where(sd<.00015,torch.ones_like(sd),sd)
    x=((X-mu)/sd).clamp(-12,12)
    dims=[X.shape[1]]+{'mlp32':[32],'mlp32x32':[32,32]}.get(method,[])+[H]
    net=torch.nn.Sequential(*[v for i in range(len(dims)-1) for v in ([torch.nn.ReLU()] if i else [])+[torch.nn.Linear(dims[i],dims[i+1])]])
    opt=torch.optim.AdamW(net.parameters(),lr=.009 if len(dims)>2 else .024,weight_decay=.15)
    mask=torch.ones_like(Y)
    if method=='hazard':mask[:,1:]=Y[:,:-1]
    if method=='weighted':
        # Amplify positions where the next accepted token can change the net decision.
        dv=1-(price[1:]-price[:-1])*130.
        mask[:,1:]=torch.where(Y[:,1:]>0,dv.abs(),(1-dv).abs()).clamp(.15,3)
    generator=torch.Generator().manual_seed(911+seed)
    for epoch in range(20):
        for idx in torch.randperm(len(x),generator=generator).split(256):
            z=net(x[idx])
            if method=='direct' or method=='weighted':
                # Direct E[N(k)] by cumulative constrained increments.
                error=(z.sigmoid().cumsum(1)-Y[idx].cumsum(1)).square()
                loss=(error*mask[idx]).mean()
            else:
                loss=(torch.nn.functional.binary_cross_entropy_with_logits(z,Y[idx],reduction='none')*mask[idx]).sum()/mask[idx].sum()
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    return dict(mu=mu.tolist(),sd=sd.tolist(),layers=[[a.weight.detach().T.tolist(),a.bias.detach().tolist()] for a in net if isinstance(a,torch.nn.Linear)])
def bind(head,device):
    ct=lambda x:torch.as_tensor(x,dtype=torch.float32,device=device)
    return ct(head['mu']),ct(head['sd']),[(ct(w),ct(b)) for w,b in head['layers']]
def apply(head,x):
    mu,sd,layers=head
    z=((x-mu)/sd).clamp(-12,12)
    for j,(w,b) in enumerate(layers):
        z=torch.addmm(b,z if j==0 else z.relu(),w)
    return z
def survival(z,method):
    p=z.sigmoid()
    if method=='hazard':return p.cumprod(1)
    if method in ('direct','weighted'):return p
    return p.cummin(1).values
def data():
    with np.load('analysis/dev.npz') as a:return {k:a[k] for k in a.files}
def dataset(extra):
    import csv
    p=Path('old/results/detail-32')
    samples=[]
    for c in read(p/'plan.json'):
        for r in read(p/'prefixes'/(c['key']+'.json')):
            z=sorted(r['rows'],key=lambda d:(d['k'],d['repeat']))
            arr=np.array([[x['stages_ms'][k] for x in z] for k in ('proposal','verify_inclusive')]).reshape(2,15,3).mean(2)
            samples.append((c['key'],c['group'],arr.ravel()))
    return samples
def costbook(keys,samples,fee):
    t=[]
    for g,ctx in zip(GROUPS,[.9,3.3]):
        subset=[v for k,group,v in samples if k in keys and g==group]
        assert subset
        t.append(np.r_[np.mean(subset,axis=0),fee[g]])
    slope=(t[1]-t[0])/2.4
    return tensor(np.stack((t[0]-.9*slope,slope)))
def fit_all(name,family):
    import statistics
    torch.set_num_threads(1)
    folder=Path('fit')/(name+'-'+family)
    folder.mkdir(exist_ok=True,parents=True)
    if (folder/'done.json').exists():return
    ds=data();x,y,ctx=map(tensor,(ds['x'],ds['y'],ds['ctx']))
    samples=dataset(ds)
    fee={g:1e3*statistics.median(r['host_s'] for r in read(Path('old/results/probe-15/costs')/(g+'.json'))['checks'] if r['method']=='utility') for g in GROUPS}
    cv=folds(ds['key'])
    records=[]
    for o in range(5):
        target=folder/f'o{o}.npz'
        if target.exists():continue
        train=cv!=o
        inner=folds(ds['key'][train],tag='inner')
        prob=np.zeros((len(y),14,15),'f')
        for e in range(5):
            tr=train.copy()
            if e==4:
                if o==4:continue
                hold=~tr
            else:
                hold=np.zeros(len(x),bool);hold[train]=inner==e
                tr=tr&~hold
            assert not set(ds['key'][hold])&set(ds['key'][tr])
            book=costbook(set(ds['key'][tr]),samples,fee)
            fresh=dict(method=name,features=family,book=book.tolist(),heads={})
            for m in range(1,15):
                X=features(x[:,:m],ctx,family,book)
                h=trained(X[tr],y[tr],name,446,tensor(ds['t'][tr].mean(0)))
                prob[hold,m-1]=survival(apply(bind(h,'cpu'),X[hold]),name).numpy()
        assert np.isfinite(prob).all()
        if o==4:
            book=costbook(set(ds['key']),samples,fee)
            full=dict(method=name,features=family,book=book.tolist(),heads={str(m):trained(features(x[:,:m],ctx,family,book),y,name,446,tensor(ds['t'].mean(0))) for m in range(1,15)})
            write(folder/'model.json',full)
        np.savez_compressed(folder/f'temp{o}.npz',p=prob)
        os.replace(folder/f'temp{o}.npz',target)
        print(name,family,o,flush=True)
    write(folder/'done.json',dict(seed=446,n=len(y),outer=4,inner=4,source='strict',groups=len(set(ds['key']))))
if __name__=='__main__': fit_all(*CANDIDATES[int(sys.argv[1])])
