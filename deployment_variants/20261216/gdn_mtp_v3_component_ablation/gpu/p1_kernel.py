import triton
import triton.language as tl
@triton.jit
def sum_exp(L,T,A,V:tl.constexpr,S:tl.constexpr,R:tl.constexpr,B:tl.constexpr):
 j=tl.program_id(0)
 i=j*B+tl.arange(0,B)
 p=tl.load(L+R*S+tl.load(T+R).to(tl.int32)).to(tl.float32)
 x=tl.load(L+R*S+i,i<V,other=p).to(tl.float32)-p
 tl.store(A+j,tl.sum(tl.where(i<V,tl.exp(x),0.0)))
@triton.jit
def finish(A,F,R:tl.constexpr,P:tl.constexpr,B:tl.constexpr):
 i=tl.arange(0,B)
 tl.store(F+8*R,1.0/tl.sum(tl.load(A+i,i<P,other=0.)))
def current(seg,r):
 sum_exp[(seg.parts,)](seg.logits,seg.tokens,seg.reduction,seg.logits.shape[-1],seg.logits.stride(0),r,seg.block,num_warps=4)
 finish[(1,)](seg.reduction,seg.values,r,seg.parts,triton.next_power_of_2(seg.parts),num_warps=4)
