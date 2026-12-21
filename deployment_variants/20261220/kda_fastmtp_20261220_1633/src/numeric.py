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
@triton.jit(do_not_specialize=['m'])
def _bmm(X,W,Y,m,K:tl.constexpr,N:tl.constexpr,X0:tl.constexpr,X1:tl.constexpr,X2:tl.constexpr,W0:tl.constexpr,W1:tl.constexpr,W2:tl.constexpr,Y0:tl.constexpr,Y1:tl.constexpr,Y2:tl.constexpr):
 h=tl.program_id(1);a=tl.arange(0,16);b=tl.program_id(0)*64+tl.arange(0,64)
 acc=tl.full((16,64),0.,tl.float32)
 for i in range(0,tl.cdiv(K,64)):
  z=i*64+tl.arange(0,64)
  x=tl.load(X+h*X0+a[:,None]*X1+z[None,:]*X2,(a[:,None]<m)&(z[None,:]<K),other=0.)
  w=tl.load(W+h*W0+z[:,None]*W1+b[None,:]*W2,(z[:,None]<K)&(b[None,:]<N),other=0.)
  acc=tl.dot(x,w,acc)
 tl.store(Y+h*Y0+a[:,None]*Y1+b[None,:]*Y2,acc,(a[:,None]<m)&(b[None,:]<N))
active=False
def install(block):
 from sglang.srt.models.bailing_moe_v3 import BailingMoeV3ForCausalLM as Model,BailingMoEGate,router_gate_matvec
 from sglang.srt.layers.logits_processor import LogitsProcessor
 from sglang.srt.layers.attention.linear.kda_backend import KDAAttnBackend
 import torch.nn.functional as F
 import numeric_mla
 old=Model.forward;linear=F.linear;head=LogitsProcessor._compute_lm_head;bmm=torch.bmm;gate=BailingMoEGate.forward
 def model(self,input_ids,positions,forward_batch,*a,**kw):
  global active
  active=forward_batch.forward_mode.is_target_verify() or forward_batch.forward_mode.is_decode()
  try:return old(self,input_ids,positions,forward_batch,*a,**kw)
  finally:active=False
 def mm(input,weight,bias=None):
  if not active:return linear(input,weight,bias)
  return fixed(input,weight,bias)
 def proj(input,mat2,*,out=None,**kw):
  if not active:return bmm(input,mat2,out=out,**kw)
  h,m,k=input.shape;n=mat2.shape[-1]
  assert m<=16 and input.dtype==mat2.dtype==torch.bfloat16 and not kw
  if out is None:out=input.new_empty(h,m,n)
  _bmm[(triton.cdiv(n,64),h)](input,mat2,out,m,k,n,*input.stride(),*mat2.stride(),*out.stride(),num_warps=4,num_stages=2)
  return out
 def lm(self,hidden_states,lm_head,embedding_bias=None):
  if not active:return head(self,hidden_states,lm_head,embedding_bias)
  assert not self.use_fp32_lm_head
  return fixed(hidden_states,lm_head.weight,embedding_bias)
 def route(self,hidden_states):
  if not active:return gate(self,hidden_states)
  return router_gate_matvec(hidden_states,self.weight)
 Model.forward=model;BailingMoEGate.forward=route;F.linear=mm;LogitsProcessor._compute_lm_head=lm;torch.bmm=proj
 init=KDAAttnBackend.__init__
 def init_kda(self,*a,**kw):
  init(self,*a,**kw)
  self.kernel_dispatcher.supports_packed_decode=False
  self._fused_chain_verify_fn=None
 KDAAttnBackend.__init__=init_kda
 if block=='A1':numeric_mla.install_ar()
