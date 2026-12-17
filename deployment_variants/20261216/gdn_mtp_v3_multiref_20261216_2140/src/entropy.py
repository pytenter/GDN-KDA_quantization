import triton
import triton.language as tl
@triton.jit
def partial(L,T,A,V:tl.constexpr,S:tl.constexpr,R:tl.constexpr,B:tl.constexpr):
    j=tl.program_id(0)
    i=j*B+tl.arange(0,B)
    mx=tl.load(L+R*S+tl.load(T+R).to(tl.int32)).to(tl.float32)
    x=tl.load(L+R*S+i,i<V,other=mx).to(tl.float32)-mx
    a=tl.where(i<V,tl.exp(x),0.)
    tl.store(A+2*j,tl.sum(a,0))
    tl.store(A+2*j+1,tl.sum(tl.where(a>0,x*a,0.),0))
@triton.jit
def reduce_h(A,F,R:tl.constexpr,P:tl.constexpr,B:tl.constexpr):
    j=tl.arange(0,B)
    t=tl.sum(tl.load(A+2*j,j<P,other=0.),0)
    q=tl.sum(tl.load(A+2*j+1,j<P,other=0.),0)
    tl.store(F+8*R+4,tl.log(t)-q/t)
def entropy(seg,r):
    partial[(seg.parts,)](seg.logits,seg.tokens,seg.reduction,seg.logits.shape[-1],seg.logits.stride(0),r,seg.block,num_warps=4)
    reduce_h[(1,)](seg.reduction,seg.values,r,seg.parts,triton.next_power_of_2(seg.parts),num_warps=4)
