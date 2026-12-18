"""Independent CPU decisions. Negative values request another segment."""
import numpy as np

def locked(m,k,name):
    if name in ('noadd','linno','c4no') and m<14:return m if k==m else -1
    if name.startswith(('lean','linear')) and name[-2:] in ('01','10','11'):
        if k==m:return m+int(name[-2] if m==1 else name[-1]) if m<15 else 15
        return k if k==m+1 else -1
    jump=2 if name=='stride' else 1
    return k if k<=m+jump or m+jump>=15 else -jump

def norm(head,x):
    z=np.clip((x-np.array(head['mu']))/np.maximum(head['sd'],1e-5),-12,12)
    for i,(w,b) in enumerate(head['layers']):z=(np.maximum(z,0) if i else z)@np.array(w)+b
    return z

def decision(c,g,name,m,h):
    h=np.array(h[:m],np.float64)
    p,e,v,lp=h[:,0],h[:,4],np.clip(h[:,3],0,40),np.clip(h[:,6],-30,0)
    if name=='topgate':
        bound=c['bounds'][g][name]
        return (m if p[-1]<bound else (-1 if m<14 else 15)),abs(p[-1]-bound),[],[]
    if name.startswith('svip-'):
        bound=c['bounds'][g][name]
        target=m
        if name=='svip-plus':target=min(15,m+1)
        elif name=='svip-min2':target=max(2,m)
        elif name=='svip-min3':target=max(3,m)
        return (target if e[-1]>bound else (-1 if m<14 else 15)),abs(e[-1]-bound),[],[]
    legacy=name in ('v3','forced')
    if legacy:
        q=c['v3'][g][name];f=c['predictors'][q['model']]
        head=f['heads'][str(m)];cost=q['rho']*(np.array(q['cost'])+q['delta'][m][1:])
        cost=cost[m-1:];kind=f['features']
        assert f['method']=='logit' and q['low']==1
    else:
        q=c['live'][g][name];kind=q['feature'];head=q['heads'][str(m)];cost=np.array(q['total'][str(m)])
    agg=np.array([sum(lp),min(p),np.mean(p),max(e),np.mean(e),min(v),p[-1]-(p[:-1].mean() if m>1 else p[0]),np.var(p),np.cumprod(p[::-1]>.9).sum(),m])
    seq=np.r_[p,e,v,lp,h[:,2]]
    x={'F0':p[-1:],'F1b':p,'F2':agg,'F1':seq,'F12':np.r_[seq,agg]}[kind]
    s=np.minimum.accumulate(1/(1+np.exp(-np.clip(norm(head,x),-500,500))))
    if name in ('c4','c4no'):
        tau=c['bounds'][g]['C4']
        return locked(m,max(m,int(np.sum(s>=tau))),name),float(np.min(abs(s-tau))),s,[]
    if name=='risk':
        margin=1-s[m-1]-c['bounds'][g]['risk']
        return (m if margin>0 else (-1 if m<14 else 15)),abs(margin),s,[]
    val=1+np.cumsum(s)[m-1:]-cost
    k=m+int(np.argmax(val));best=max(val);gap=best-sorted(val)[-2]
    opts=[b for b in q['steps'] if m+b<15]
    if not opts:return locked(m,k,name),gap,s,val
    t=np.clip(s,1e-6,1-1e-6)
    entropy=-(t*np.log(t)+(1-t)*np.log1p(-t)).mean()
    z=np.r_[s,s*s,best,entropy,gap,s[m-1:m+1]*(1-s[m-1:m+1])]
    a=norm(q['heads' if legacy else 'net'][str(m)],z)
    if legacy:
        assert q['kind'] in ('D3','D4')
        if q['kind']=='D4':a=a[:len(opts)]-q['guard']*np.sqrt(np.maximum(a[len(opts):],0))
        if q.get('restrict')=='one':opts=opts[:1];a=a[:1]
    return (-opts[int(a.argmax())] if max(a)>0 else k),min(gap,abs(max(a))),s,val

def boundaries():
    assert [locked(3,j,'lean') for j in [3,4,7]]==[3,4,-1]
    assert locked(14,15,'lean')==15 and locked(3,6,'stride')==-2 and locked(3,4,'stride')==4
    assert locked(3,4,'noadd')==-1
    assert int(np.argmax([1.,1.]))==0 and int(np.argmax([1.,1.00001]))==1
