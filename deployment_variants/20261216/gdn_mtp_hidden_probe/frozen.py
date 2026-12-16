import numpy as np,torch

from dataclasses import dataclass

from hashlib import sha256

from copy import deepcopy

from collections import Counter

torch.set_num_threads(1)

def vector(s,family,array=np,past=None):
    """Return one feature row per prefix; the caller selects the observed positions.

    Columns are p1, p2, probability gap, logit gap, full entropy, top8
    approximate entropy, log probability, and top8-renormalized p1.
    """
    p=s[:,:,0]
    entropy=s[:,:,4]
    margin=s[:,:,3].clip(0,40)
    lp=s[:,:,6].clip(-30,0)
    m=s.shape[1]
    if not m:
        return past
    mean=lambda v:v.mean(1,keepdims=True) if array is np else v.mean(1,keepdim=True)
    spread=lambda v:mean((v-mean(v))**2)
    amin=lambda v:array.amin(v,1,keepdims=True) if array is np else array.amin(v,1,keepdim=True)
    amax=lambda v:array.amax(v,1,keepdims=True) if array is np else array.amax(v,1,keepdim=True)
    agg=lambda v:(mean(v),amin(v),amax(v),spread(v))
    if family=="A":
        return p[:,-1:]
    if family=="B":
        return m*mean(lp)
    if family=="C":
        return m*mean(entropy)
    if family=="D":
        return array.concatenate((*agg(p),*agg(entropy),*agg(margin),m*mean(lp)),1)
    if family=="E":
        return p
    mtx=array.concatenate((p,entropy,margin,lp,s[:,:,2]),1)
    if family in ("F","base","shuffle"):
        return mtx if family!="base" else array.concatenate((past,mtx),1)
    # Ordered values and their first and second differences. A per-position
    # regression slope compares like units across different windows.
    extras=[]
    for v in (p,entropy,margin):
        extras.extend((*agg(v),v[:,-1:]))
        if m>1:
            d=v[:,1:]-v[:,:-1]
            # OLS slope with equispaced positions.
            b=sum((i-(m-1)/2)*v[:,i:i+1] for i in range(m))/(m*(m*m-1)/12)
            extras.extend((d,b,amax(-d)))
            if m>2:
                extras.append(d[:,1:]-d[:,:-1])
    result=array.concatenate((mtx,m*mean(lp),*extras),1)
    return array.concatenate((past,result),1) if family=="H" else result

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

def folds(keys,n=4,tag='control'):
    keys=np.asarray(keys)
    order=sorted(set(keys),key=lambda k:sha256((tag+':'+k).encode()).digest())
    di={k:i%n for i,k in enumerate(order)}
    return np.array([di[k] for k in keys])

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

def init(spec,m,device='cpu'):
    to=lambda x:torch.as_tensor(x,dtype=torch.float32,device=device)
    lo=max(m,spec['low'])
    options=[b for b in spec['steps'] if m+b<15]
    c=spec['cost']
    book={k:to(spec[k]) for k in ('rho',)}
    book.update(cost=to([x+y for x,y in zip(c,spec['delta'][m][1:])]),depth=torch.arange(1,16,device=device),lo=lo,
                neg=torch.tensor([-b for b in options],device=device,dtype=torch.long),options=options)
    h=spec['heads'].get(str(m))
    if h:book['value']=bind(h,device)
    return book

def score(p,book):
    lo=book['lo']
    survival_p=p.clamp(1e-6,1-1e-6)
    h=-(survival_p*survival_p.log()+(1-survival_p)*(1-survival_p).log()).mean(1)
    full=1+p.cumsum(1)-book['rho']*book['cost']
    valid=full[:,lo-1:]
    j=valid.argmax(1)
    best=valid.gather(1,j[:,None])[:,0]
    gap=valid.topk(2,dim=1).values
    gap=gap[:,0]-gap[:,1]
    return j+lo,best,h,gap

def design(p,m,best,h,gap):
    # Acceptance forecasts already summarize the visible features. No unseen token is used.
    return torch.cat((p,p*p,best[:,None],h[:,None],gap[:,None],p[:,m-1:m+1]*(1-p[:,m-1:m+1])),1)

def policy(p,m,spec,book):
    k,val,h,gap=score(p,book)
    mode=spec.get('restrict','free')
    if not book['options'] or mode=='single':return k
    if mode in ('static','period','noearly'):
        nxt=next((i for i in spec['schedule'] if i>m),15)
        if mode=='noearly':
            return torch.where(k==m,k,-1)
        if nxt==15:return k
        return torch.where(k<=nxt,k,m-nxt)
    kind=spec['kind']
    if kind in ('B','C'):
        signal=h if kind=='B' else gap
        edge=spec['threshold']
        low=signal<edge[0];high=signal>=edge[1]
        index=torch.where(low,0,torch.where(high,2,1))
        if 'map' not in book:return index
        action=book['map'].index_select(0,index)
        return torch.where(action==0,k,action)
    raw=apply(book['value'],design(p,m,val,h,gap))
    r=len(book['options'])
    if kind=='D1':raw=raw-val[:,None]
    if kind=='D4':raw=raw[:,:r]-spec['guard']*raw[:,r:].clamp_min(0).sqrt()
    if mode=='one':
        return torch.where(raw[:,0]>0,-1,k)
    i=raw.argmax(1)
    return torch.where(raw.gather(1,i[:,None])[:,0]>0,book['neg'].index_select(0,i),k)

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
                        pass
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
                        pass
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

def fit3(d,price,model,kind,steps,low=1,reg=50,guard=.15):
    spec=dict(**price,model=model,kind=kind,steps=steps,low=low,reg=reg,heads={},guard=guard)
    if kind in ('B','C'):
        spec['map']={}
        k,v,h,g=score(d['p'][:,0],entry(spec,1))
        spec['threshold']=torch.quantile(h if kind=='B' else g,torch.tensor([.33,.67])).tolist()
    estimate(d,spec,training=True)
    return spec
