"""Causal scalar features shared by NumPy fitting and the GPU controller."""

import numpy as np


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


def shuffled(s,seed):
    r=np.random.default_rng(seed)
    ix=np.argsort(r.random(s.shape[:2]),axis=1,kind="stable")
    return np.take_along_axis(s,ix[:,:,None],axis=1)


def trends(p):
    assert p.shape[1]==3
    d=np.diff(p,axis=1)
    total=p[:,-1]-p[:,0]
    out=np.select([d.min(1)<=-.20,np.ptp(p,1)<=.03,(d>=-.015).all(1)&(total>.03),
                   (d<=.015).all(1)&(total<-.03),d[:,0]<0,d[:,0]>0],
                  ["sharp-drop","steady","rising","falling","down-up","up-down"],default="steady")
    return out
