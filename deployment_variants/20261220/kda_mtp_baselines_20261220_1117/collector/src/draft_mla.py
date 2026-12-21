"""Draft extend only. Independent of the 16-way target verification kernel."""
import torch,triton,triton.language as tl
@triton.jit
def _p26_postcommit_mla(Q,K,OUT,LSE,IND,PTR,TAIL,S:tl.constexpr,R:tl.constexpr,KV:tl.constexpr,SCALE:tl.constexpr,W:tl.constexpr,SPLITS:tl.constexpr,B:tl.constexpr):
    split=tl.program_id(0)
    x=tl.arange(0,16)
    r=tl.program_id(1)*4+x//4
    h=tl.program_id(2)*4+x%4
    d=tl.arange(0,512)
    p=tl.arange(0,64)
    start=tl.load(PTR)
    n=tl.load(PTR+1)-start
    q=tl.load(Q+(r*S+h*R)[:,None]+d[None,:],r[:,None]<W,other=0.)
    rope=tl.load(Q+(r*S+h*R)[:,None]+512+p[None,:],r[:,None]<W,other=0.)
    M=tl.full((16,),-1.e30,tl.float32)
    Z=tl.full((16,),0.,tl.float32)
    A=tl.full((16,512),0.,tl.float32)
    for t in tl.range(split*B,n+W,SPLITS*B):
        j=t+tl.arange(0,B)
        hist=tl.load(IND+start+j,j<n,other=0)
        app=tl.load(TAIL+(j-n),(j>=n)&(j<n+W),other=0)
        loc=tl.where(j<n,hist.to(tl.int64),app.to(tl.int64))
        k=tl.load(K+loc[:,None]*KV+d[None,:],j[:,None]<n+W,other=0.)
        pos=tl.load(K+loc[:,None]*KV+512+p[None,:],j[:,None]<n+W,other=0.)
        scores=tl.dot(q,tl.trans(k))+tl.dot(rope,tl.trans(pos))
        scores=tl.where((r[:,None]<W)&(j[None,:]<=n+r[:,None]),scores*SCALE,-float('inf'))
        mx=tl.maximum(M,tl.max(scores,1))
        u=tl.exp(M-mx)
        y=tl.exp(scores-mx[:,None])
        A=A*u[:,None]+tl.dot(y.to(tl.bfloat16),k)
        Z=Z*u+tl.sum(y,1)
        M=mx
    z=(r*16+h)*SPLITS+split
    tl.store(OUT+z[:,None]*512+d[None,:],A/tl.maximum(Z,1.e-20)[:,None],r[:,None]<W)
    tl.store(LSE+z,M+tl.log(tl.maximum(Z,1.e-20)),r<W)
@triton.jit
def _p26_reduce(P,L,Y,SPLITS:tl.constexpr):
    a=tl.program_id(0)
    d=tl.arange(0,512)
    s=tl.arange(0,SPLITS)
    t=tl.load(L+a*SPLITS+s)
    u=tl.exp(t-tl.max(t,0))
    v=tl.load(P+(a*SPLITS+s[:,None])*512+d[None,:])
    tl.store(Y+a*512+d,tl.sum(v*u[:,None],0)/tl.sum(u,0))
def solve(q,k,v,out,ptr,idx,append,scale,w,s,mark):
    assert s in (8,16,32) and 2<=w<=16 and k.data_ptr()==v.data_ptr()
    assert k.stride(0)==v.stride(0) and k.stride(-1)==q.stride(-1)==1
    assert out.is_contiguous() and q.numel()==w*16*576 and k.dtype==q.dtype==torch.bfloat16
    q=q.view(w,16,576)
    p=q.new_empty((w*16,s,512),dtype=torch.float32)
    l=q.new_empty((w*16,s),dtype=torch.float32)
    if mark:mark('scan_0')
    _p26_postcommit_mla[(s,triton.cdiv(w,4),4)](q,k,p,l,idx,ptr,append,q.stride(0),q.stride(1),k.stride(0),scale,w,s,32,num_warps=4,num_stages=1)
    if mark:mark('scan_1');mark('merge_0')
    _p26_reduce[(16*w,)](p,l,out,s,num_warps=4)
    if mark:mark('merge_1')
    return out,l
