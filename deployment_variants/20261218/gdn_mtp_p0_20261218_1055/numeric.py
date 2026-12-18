"""Fixed accumulation tiles for the target projections only. Never creates extra query rows."""
import torch,triton,triton.language as tl
@triton.jit(do_not_specialize=['m'])
def _linear(X,W,O,m,K:tl.constexpr,N:tl.constexpr,S:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr):
 i=tl.arange(0,16);j=tl.program_id(0)*BN+tl.arange(0,BN)
 acc=tl.zeros([16,BN],tl.float32)
 for block in range(0,tl.cdiv(K,BK)):
  z=block*BK+tl.arange(0,BK)
  a=tl.load(X+i[:,None]*S+z[None,:],mask=(i[:,None]<m)&(z[None,:]<K),other=0.)
  b=tl.load(W+j[:,None]*K+z[None,:],mask=(j[:,None]<N)&(z[None,:]<K),other=0.)
  acc=tl.dot(a,tl.trans(b),acc)
 tl.store(O+i[:,None]*N+j[None,:],acc,mask=(i[:,None]<m)&(j[None,:]<N))
def fixed(x,w,bias=None):
 n,k=w.shape
 assert x.ndim==2 and x.shape[1]==k and x.stride(1)==1 and w.is_contiguous() and x.dtype==w.dtype==torch.bfloat16 and 1<=len(x)<=16
 y=x.new_empty((len(x),n))
 _linear[(triton.cdiv(n,64),)](x,w,y,len(x),k,n,x.stride(0),64,64,num_warps=4,num_stages=3)
 return y if bias is None else y+bias
mode='';active=False;seen=set()
def install(fix,ar):
 global mode
 mode=fix
 if fix in ('aligned2','nogdn','nohead','noproj','noattn','norm'):
  from sglang.kernels.ops.attention.fla import layernorm_gated as gate
  old_rows=gate.calc_rows_per_block
  def rows(m,device):
   if active:
    if m not in seen and torch.cuda.is_current_stream_capturing():
     seen.add(m);print('P0_NORM',m,old_rows(m,device),1,flush=True)
    return 1
   return old_rows(m,device)
  gate.calc_rows_per_block=rows
 if fix in ('original','decoder','alloff'):return
 import torch.nn.functional as functional
 from sglang.srt.layers.logits_processor import LogitsProcessor
 orig=functional.linear
 def linear(input,weight,bias=None):
  if not active or fix=='noproj' or fix=='ba' and weight.shape[0]!=64:return orig(input,weight,bias)
  y=fixed(input,weight,bias)
  key=(len(input),tuple(weight.shape))
  if key not in seen and torch.cuda.is_current_stream_capturing():
   seen.add(key);print('P0_GEMM',key,flush=True)
  return y
 functional.linear=linear
 orig_head=LogitsProcessor._compute_lm_head
 def head(self,hidden_states,lm_head,embedding_bias=None):
  if not active or fix in ('ba','proj','nohead'):return orig_head(self,hidden_states,lm_head,embedding_bias)
  assert not self.use_fp32_lm_head
  return fixed(hidden_states,lm_head.weight,embedding_bias)
 LogitsProcessor._compute_lm_head=head
 if fix in ('gemm','proj','ba','norm'):return
 import coherent
 coherent.install(fix,ar)
