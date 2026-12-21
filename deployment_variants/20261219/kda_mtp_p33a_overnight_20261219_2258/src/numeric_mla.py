"""Full history, absolute KV tiling for Ling. Same reduction at all widths.
Adapted from SGLang VerifyMLA and historical grouped.py, TP1 single chain only.
"""
import torch,triton,triton.language as tl
@triton.jit
def _att(Q,K,OUT,LSE,IND,PTR,TAIL,S:tl.constexpr,R:tl.constexpr,KV:tl.constexpr,SCALE:tl.constexpr,W:tl.constexpr,AR:tl.constexpr,B:tl.constexpr):
    split=tl.program_id(0)
    x=tl.arange(0,16)
    r=tl.program_id(1)*4+x//4
    h=tl.program_id(2)*4+x%4
    d=tl.arange(0,512)
    p=tl.arange(0,64)
    start=tl.load(PTR)
    n=tl.load(PTR+1)-start
    if AR: n=n-1
    q=tl.load(Q+(r*S+h*R)[:,None]+d[None,:],r[:,None]<W,other=0.)
    rope=tl.load(Q+(r*S+h*R)[:,None]+512+p[None,:],r[:,None]<W,other=0.)
    M=tl.full((16,),-1.e30,tl.float32)
    Z=tl.full((16,),0.,tl.float32)
    A=tl.full((16,512),0.,tl.float32)
    for t in tl.range(split*B,n+W,16*B):
        j=t+tl.arange(0,B)
        if AR:
            loc=tl.load(IND+start+j,j<n+1,other=0)
        else:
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
    z=(r*16+h)*16+split
    tl.store(OUT+z[:,None]*512+d[None,:],A/tl.maximum(Z,1.e-20)[:,None],r[:,None]<W)
    tl.store(LSE+z,M+tl.log(tl.maximum(Z,1.e-20)),r<W)
@triton.jit
def _merge(P,L,Y):
    a=tl.program_id(0)
    d=tl.arange(0,512)
    s=tl.arange(0,16)
    t=tl.load(L+a*16+s)
    u=tl.exp(t-tl.max(t,0))
    v=tl.load(P+(a*16+s[:,None])*512+d[None,:])
    tl.store(Y+a*512+d,tl.sum(v*u[:,None],0)/tl.sum(u,0))
def solve(q,k,v,out,ptr,idx,append,scale,w,ar=False):
    assert k.data_ptr()==v.data_ptr() and k.stride(0)==v.stride(0) and k.stride(-1)==q.stride(-1)==1
    assert out.is_contiguous() and q.numel()==w*16*576 and k.dtype==q.dtype==torch.bfloat16
    q=q.view(w,16,576)
    p=q.new_empty((w*16,16,512),dtype=torch.float32)
    l=q.new_empty((w*16,16),dtype=torch.float32)
    _att[(16,triton.cdiv(w,4),4)](q,k,p,l,idx,ptr,append,q.stride(0),q.stride(1),k.stride(0),scale,w,ar,32,num_warps=4,num_stages=1)
    _merge[(16*w,)](p,l,out,num_warps=4)
    return out
def install_ar():
    from sglang.srt.layers.attention.triton_backend import TritonAttnBackend,KVWriteLoc
    old=TritonAttnBackend.forward_decode
    def decode(self,q,k,v,layer,forward_batch,save_kv_cache=True,sinks=None,score_mod=None,aux_tensors=None):
        if self.is_draft_runner:return old(self,q,k,v,layer,forward_batch,save_kv_cache,sinks,score_mod,aux_tensors)
        assert self.use_mla and layer.k_scale is None and score_mod is None and sinks is None and aux_tensors is None
        assert layer.layer_id in (3,7,11,15,19,23) and len(q)==1 and self.page_size==1
        m=self.forward_metadata
        if save_kv_cache:
            self.token_to_kv_pool.set_kv_buffer(layer,KVWriteLoc(forward_batch.out_cache_loc,m.swa_out_cache_loc,full_loc=m.out_cache_loc_full_physical),k,v)
        kb,vb=self.token_to_kv_pool.get_kv_buffer(layer.layer_id)
        return solve(q,kb,vb,q.new_empty((1,16*512)),m.kv_indptr,m.kv_indices,forward_batch.out_cache_loc,layer.scaling,1,True)
    TritonAttnBackend.forward_decode=decode
