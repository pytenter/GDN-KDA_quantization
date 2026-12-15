"""Cross-fitted backward evaluation with a once-only segmented cost ledger."""
import torch, numpy as np
from utility_models import folds
from decide3 import init,score,design,policy
from predict3 import tensor
from collections import Counter
from copy import deepcopy
SETS=[[1],[1,2],[1,2,3,4],[1,2,3,4,6]]
SCHEDULES=[list(range(1,15,b)) for b in range(1,5)]+[[1,2,4,8,12],[1,3,6,10,14],[3,6,9,12]]
def ridge(x,y,l2):
    bias=y.mean(0);mu=x.mean(0);sd=x.std(0,unbiased=False).clamp_min(.005)
    z=((x-mu)/sd).clip(-12,12).double()
    w=torch.linalg.solve(z.T@z+torch.eye(z.shape[1])*l2,z.T@(y-bias).double()).float()
    return dict(mu=mu.tolist(),sd=sd.tolist(),layers=[[w.tolist(),bias.tolist()]])
def entry(spec,m):
    b=init(spec,m)
    if 'map' in spec and str(m) in spec['map']:b['map']=torch.LongTensor(spec['map'][str(m)])
    return b
def estimate(d,spec,training=False,collect=False):
    n,t,key,p=d['n'],d['t'],d['key'],d['p']
    ii=torch.arange(len(n));cost=tensor(spec['cost']);fee=tensor(spec['fee']);delta=tensor(spec['delta'])
    rho=spec['rho'];kind=spec['kind'];rows={};events=[];decision={}
    first=spec.get('first',1)
    groups=folds(key,4,'net-holdout') if training else None
    for m in range(14,first-1,-1):
        y=p[:,m-1];book=entry(spec,m)
        k,V,h,gap=score(y,book);base=n[ii,k-1]-rho*(t[ii,k-1]+delta[m,k])
        opt=book['options']
        decision[m]=k
        if opt:
            pay=torch.stack([rows[m+b]['u']-rho*(delta[m,m+b]+fee[b]) for b in opt],1)
            net=pay-base[:,None]
            if training:
                X=design(y,m,V,h,gap)
                # D1 predicts continuation value; D2 regresses paired gains.
                # D3 pools the interval heads with shrinkage and an explicit b feature.
                if kind in ('B','C'):
                    signal=h if kind=='B' else gap
                    pos=policy(y,m,spec,book)
                    def trainmask(mask):
                        table=[]
                        for j in range(3):
                            ok=(pos==j)&mask
                            z=net[ok].mean(0) if int(ok.sum())>=8 else net[mask].mean(0)
                            table.append(-opt[int(z.argmax())] if z.max()>0 else 0)
                        return table
                    spec['map'][str(m)]=trainmask(torch.ones(len(ii),dtype=torch.bool))
                def learn(mask):
                    if kind in ('B','C'):return torch.LongTensor(trainmask(mask))
                    target=(pay-V[:,None]) if kind=='V2matched' else (pay if kind=='D1' else net)
                    if kind=='D3':
                        # Pooled plus interval-specific residual gains.
                        pooled=ridge(X[mask],target[mask].mean(1,keepdim=True),spec['reg'])
                        res=ridge(X[mask],target[mask]-target[mask].mean(1,keepdim=True),4*spec['reg'])
                        for j in (0,1):
                            res['layers'][0][j]=(tensor(res['layers'][0][j])+tensor(pooled['layers'][0][j])).tolist()
                        return res
                    state=ridge(X[mask],target[mask],spec['reg'])
                    if kind=='D4':
                        from predict3 import apply,bind
                        # Residual variance is estimated out of fold within the training subset.
                        resid=torch.empty_like(target)
                        for part in (0,1):
                            held=mask&torch.as_tensor(groups%2==part)
                            other=mask&~held
                            if not held.any():continue
                            h0=ridge(X[other],target[other],spec['reg'])
                            resid[held]=(apply(bind(h0,'cpu'),X[held])-target[held])**2
                        noise=ridge(X[mask],resid[mask],spec['reg']*5)
                        for j in (0,1):
                            state['layers'][0][j]=torch.cat((tensor(state['layers'][0][j]),tensor(noise['layers'][0][j])),-1).tolist()
                    return state
                if kind not in ('B','C'):spec['heads'][str(m)]=learn(torch.ones(len(ii),dtype=torch.bool))
                # Only held-out actions are propagated to the preceding decision.
                act=torch.zeros_like(k)
                for part in range(4):
                    held=torch.as_tensor(groups==part)
                    if not held.any():continue
                    assert not set(key[groups!=part])&set(key[groups==part])
                    hd=learn(~held)
                    if kind in ('B','C'):book['map']=hd
                    else:
                        from predict3 import bind
                        book['value']=bind(hd,'cpu')
                    act[held]=policy(y[held],m,spec,book)
            else:act=policy(y,m,spec,book)
            if collect:
                for j,b in enumerate(opt):
                    events.append(dict(m=m,b=b,chosen=int((act==-b).sum()),count=len(n),paired_gain=net[:,j].mean().item(),beneficial=(net[:,j]>0).float().mean().item(),gap=gap.mean().item(),selected_gain=net[act==-b,j].mean().item() if (act==-b).any() else None))
        else:act=k
        decision[m]=act
        u=base.clone()
        for j,b in enumerate(opt):u=torch.where(act==-b,pay[:,j],u)
        rows[m]=dict(u=u)
    # Re-evaluate the chosen path; charge each observation once and telescope split costs.
    seen=torch.full_like(ii,first);k=torch.zeros_like(ii)
    charge=torch.full((len(n),),float(fee[first]))
    path=torch.zeros((len(n),15),dtype=torch.long)
    for m in range(first,15):
        act=decision[m];use=(seen==m)&(k==0);path[use,m]=act[use]
        lock=use&(act>0);k[lock]=act[lock]
        charge[lock]+=delta[m,k[lock]]
        nxt=use&(act<0);seen[nxt]=m-act[nxt]
        charge[nxt]+=fee[-act[nxt]]+delta[m,seen[nxt]]
    assert (k>=spec['low']).all() and (k<=15).all()
    N=n[ii,k-1];sec=t[ii,k-1]+charge
    if spec.get('restrict','free')=='free':
        assert torch.allclose(N-rho*sec,rows[first]['u']-rho*fee[first],atol=1e-4)
    return dict(k=k,N=N,sec=sec,path=path,fee=charge,events=events)
def take(ds,p,mask):
    return dict(key=ds['key'][mask],n=tensor(ds['n'][mask]),t=tensor(ds['t'][mask]),p=tensor(p[mask]))
def summary(result):
    a=result['path'];k=result['k']
    return dict(tok_s=float(result['N'].double().sum()/result['sec'].double().sum()),tokens=int(result['N'].sum()),seconds=float(result['sec'].double().sum()),prefixes=len(k),depth=float(k.float().mean()),checks=float((a!=0).float().sum()/len(k)),short=float((k<=2).float().mean()),deep=float((k>7).float().mean()),overhead_us=float(result['fee'].mean()*1e6))
def fit(d,price,model,kind,steps,low=1,reg=50,guard=.15):
    spec=dict(**price,model=model,kind=kind,steps=steps,low=low,reg=reg,heads={},guard=guard)
    if kind in ('B','C'):
        spec['map']={}
        k,v,h,g=score(d['p'][:,0],entry(spec,1))
        spec['threshold']=torch.quantile(h if kind=='B' else g,torch.tensor([.33,.67])).tolist()
    estimate(d,spec,training=True)
    return spec
