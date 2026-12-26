"""SGLang's B-Snapshot pool, convolution and scatter commit. Replace only
the verify recurrence with the same FP32 operator/tiling as aligned2.
This file runs in the worker's private overlay. Unit of work is B=1.
"""
import torch,triton,triton.language as tl
from coherent import _update

@triton.jit(do_not_specialize=['length'])
def _verify(S,Slot,I,ISlot,Q,K,V,A,B,AL,DT,O,length,
            QS:tl.constexpr,KS:tl.constexpr,VS:tl.constexpr,AS:tl.constexpr,BS:tl.constexpr,
            SI:tl.constexpr,ST:tl.constexpr,BV:tl.constexpr):
 hv=tl.program_id(0);vh=tl.program_id(1);kh=hv//2
 sk=tl.arange(0,128);sv=vh*BV+tl.arange(0,BV)
 slot=tl.load(Slot).to(tl.int32)
 inter=tl.load(ISlot).to(tl.int32)
 if slot<0:
  return
 if inter<0:
  return
 off=(hv*128+sv[:,None])*128+sk[None,:]
 h=tl.load(S+slot*524288+off).to(tl.float32)
 for i in range(0,length):
  k=tl.load(K+i*KS+kh*128+sk).to(tl.float32)
  v=tl.load(V+i*VS+hv*128+sv).to(tl.float32)
  q=tl.load(Q+i*QS+kh*128+sk).to(tl.float32)
  a=tl.load(A+i*AS+hv).to(tl.float32)+tl.load(DT+hv).to(tl.float32)
  b=tl.load(B+i*BS+hv).to(tl.float32)
  g=-tl.exp(tl.load(AL+hv).to(tl.float32))*tl.where(a<=20.,tl.log(1.+tl.exp(a)),a)
  beta=1./(1.+tl.exp(-b))
  h,d,kn=_update(h,k,v,g,beta)
  q=q/tl.sqrt(tl.sum(q*q,0)+1.e-6)*0.08838834764831845
  y=tl.sum(h*q[None,:],1)
  tl.store(O+(i*32+hv)*128+sv,y)
  tl.store(I+inter*SI+i*ST+off,h)

def snapshot(**kw):
    s=kw['ssm_states']
    buf=kw['intermediate_states_buffer']
    dst=kw.get('intermediate_state_indices')
    src=kw['cache_indices']
    if dst is None: dst=src
    assert s.ndim==4 and tuple(s.shape[1:])==(32,128,128) and s.is_contiguous()
    assert buf.ndim==5 and tuple(buf.shape[2:])==(32,128,128) and buf.stride()[-3:]==(16384,128,1)
    assert buf.dtype==s.dtype==torch.float32 and src.numel()==dst.numel()==1
    # Single-chain top-1, the parent of row i is always row i-1.
    v0=kw['v']; L=v0.numel()//4096
    assert 2<=L<=16 and buf.shape[1]>=L
    q,k,v,a,b=[kw[x].view(L,n) for x,n in zip(('q','k','v','a','b'),(2048,2048,4096,32,32))]
    assert all(t.stride(-1)==1 for t in (q,k,v,a,b)) and v.dtype==torch.bfloat16
    out=torch.empty_like(v0,memory_format=torch.contiguous_format)
    _verify[(32,16)](s,src,buf,dst,q,k,v,a,b,kw['A_log'],kw['dt_bias'],out,L,
       *(t.stride(0) for t in (q,k,v,a,b)),buf.stride(0),buf.stride(1),8,
       num_warps=1,num_stages=1,enable_fp_fusion=False)
    return out
