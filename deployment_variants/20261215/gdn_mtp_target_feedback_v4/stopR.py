"""Single linear-head policy. All tensor work is GPU-side; no future model inputs."""
import triton
import triton.language as tl
@triton.jit
def f0(X,B,M:tl.constexpr):
    j=tl.arange(0,16)
    ok=j<M
    p=tl.load(X+j*8,ok,0.)
    e=tl.load(X+j*8+4,ok,0.)
    margin=tl.load(X+j*8+3,ok,1e9)
    logs=tl.load(X+j*8+6,ok,0.)
    mu=tl.sum(p,0)/M
    end=X+(M-1)*8
    tl.store(B,tl.load(end))
    tl.store(B+1,tl.load(end+1))
    tl.store(B+2,tl.load(end+3))
    tl.store(B+3,tl.load(end+4))
    tl.store(B+4,tl.load(end+6))
    tl.store(B+5,tl.load(end+2))
    tl.store(B+6,M+0.)
    tl.store(B+7,tl.sum(logs,0))
    tl.store(B+8,tl.min(tl.where(ok,p,1e9),0))
    tl.store(B+9,mu)
    tl.store(B+10,tl.max(e,0))
    tl.store(B+11,tl.sum(e,0)/M)
    tl.store(B+12,tl.min(margin,0))
    den=tl.maximum(1,M-1)
    tl.store(B+13,(tl.load(end)-tl.load(X))/den)
    tl.store(B+14,(tl.load(end+4)-tl.load(X+4))/den)
    tl.store(B+15,(M-1-tl.max(tl.where(ok&(p<0.9),j,-1),0)).to(tl.float32))
    tl.store(B+16,tl.sum(tl.where(ok,(p-mu)*(p-mu),0.),0)/M)
@triton.jit
def score(B,H,IDX,MU,SD,W,BIAS,LOGITS,D:tl.constexpr,PAD:tl.constexpr):
    j=tl.program_id(0)
    i=tl.arange(0,PAD)
    mask=i<D
    pos=tl.load(IDX+i,mask,0)
    now=tl.load(B+pos,pos<17,0.)
    hist=tl.load(H+pos-17,pos>=17,0.)
    x=tl.where(pos<17,now,hist)
    mu=tl.load(MU+i,mask,0.)
    sd=tl.load(SD+i,mask,1.)
    w=tl.load(W+i*16+j,mask,0.)
    y=tl.minimum(8.,tl.maximum(-8.,(x-mu)/sd))
    tl.store(LOGITS+j,tl.load(BIAS+j)+tl.sum(w*y,0))
@triton.jit
def vote(LOGITS,COST,SLOPE,CTX,ANS,M:tl.constexpr,RHO:tl.constexpr,CENTER:tl.constexpr,
         EDGE:tl.constexpr,RULE:tl.constexpr,CONTEXT:tl.constexpr):
    j=tl.arange(0,16)
    l=tl.load(LOGITS+j)
    p=tl.exp(l-tl.max(l,0))
    p=p/tl.sum(p,0)
    if RULE==0:
        gain=tl.sum(tl.where(j>=M,p,0.),0)
    else:
        cost=tl.load(COST+tl.maximum(j-1,0))
        if CONTEXT:
            scale=(tl.load(CTX)-CENTER)*.0001
            cost+=scale*tl.load(SLOPE+tl.maximum(j-1,0))
        base=tl.sum(tl.where(j==M,cost,0.),0)
        delta=tl.maximum(0,tl.minimum(j[:,None],j[None,:])-M)
        u=tl.sum(delta.to(tl.float32)*p[None,:],1)-RHO*(cost-base)
        if RULE==1:
            gain=tl.sum(tl.where(j==M+1,u,0.),0)
        else:
            gain=tl.max(tl.where(j>M,u,-1e8),0)
    tl.store(ANS,tl.where(gain>EDGE,15 if M==14 else -1,M))
def fast(fb,g,name,m,a):
    entry,idx,c,slope=fb.pending[g,name]
    mu,sd,params=fb.heads[g,name]
    assert len(params)==1 and entry['model']['arch']=='multi'
    w,b=params[0];assert w.is_contiguous()
    n=mu.numel()
    f0[(1,)](fb.seg.values,fb.f0,m,num_warps=1)
    score[(16,)](fb.f0,fb.hist,idx,mu,sd,w,b,fb.z,n,triton.next_power_of_2(n),num_warps=1)
    vote[(1,)](fb.z,c,slope,fb.rules.context,a,m,entry['book']['rho'],entry['book']['center'],float(entry['edge']),{'threshold':0,'myopic':1,'look':2}[entry['rule']],entry['context'],num_warps=1)

