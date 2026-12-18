"""Read-only copies on the target side inside captured verification graphs."""
import torch
from functools import wraps
bank={};order=[];meta={};params={}
def take(label,v):
 if label not in bank:return
 x=v.reshape(v.shape[0],-1)
 if not torch.cuda.is_current_stream_capturing():return
 assert x.shape[0]<=16 and x.shape[1]<=bank[label].shape[1],(label,x.shape)
 meta[label]=x.shape[1]
 bank[label][:x.shape[0],:x.shape[1]].copy_(x)
def init():
 from sglang.srt.models import qwen3_5 as q
 for layer in range(32):
  if layer in (0,1,2,3):
   names=[('x',4096),('qkvz',16384),('ba',128),('core',4096)] if layer<3 else [('q',4096),('k',1024),('v',1024),('core',4096)]
   for key,size in names:bank[str(layer)+'.'+key]=torch.empty((16,size),device='cuda',dtype=torch.bfloat16)
  for key in ('attn','mlp','resid'):bank[str(layer)+'.'+key]=torch.empty((16,4096),device='cuda',dtype=torch.bfloat16)
 orig=q.Qwen3_5GatedDeltaNet._forward_input_proj
 @wraps(orig)
 def proj(self,x):
  y=orig(self,x)
  if getattr(self,'layer_id',-1) in (0,1,2) and x.shape[0]<=16 and torch.cuda.is_current_stream_capturing():
   n=str(self.layer_id)+'.'
   take(n+'x',x);take(n+'qkvz',y[0]);take(n+'ba',y[1])
   params[n+'ba']=self.in_proj_ba.weight;params[n+'qkvz']=self.in_proj_qkvz.weight
  return y
 q.Qwen3_5GatedDeltaNet._forward_input_proj=proj
 def patch(klass,method,kind):
  f=getattr(klass,method)
  @wraps(f)
  def hook(self,*a,**kw):
   y=f(self,*a,**kw)
   if self.layer_id<32 and torch.cuda.is_current_stream_capturing():
    n=str(self.layer_id)+'.'
    if kind=='attn':take(n+kind,y)
    else:
     take(n+kind,y[0])
     if y[1] is not None:take(n+'resid',y[1])
   return y
  setattr(klass,method,hook)
 patch(q.Qwen3_5GatedDeltaNet,'forward','attn')
 patch(q.Qwen3_5AttentionDecoderLayer,'self_attention','attn')
 for cls in (q.Qwen3_5LinearDecoderLayer,q.Qwen3_5AttentionDecoderLayer):patch(cls,'forward','mlp')
 import importlib
 mod=importlib.import_module('sglang.kernels.ops.attention.fla.gdn_replayssm_spec_decode')
 call=mod.gdn_replayssm_spec_decode
 import inspect
 idx=[0]
 @wraps(call)
 def gate(*a,**kw):
  result=call(*a,**kw)
  if torch.cuda.is_current_stream_capturing():
   take(str(idx[0]%24)+'.core',kw['out'])
   idx[0]+=1
  return result
 mod.gdn_replayssm_spec_decode=gate
def get(w):
 return {k:v[:w,:meta[k]].cpu() for k,v in bank.items() if k in meta}
def describe(left,right):
 s=0; mask={}
 for key,a in left.items():
  b=right[key];m=min(len(a),len(b));x=a[:m].float();y=b[:m].float()
  if torch.equal(x,y):continue
  if not s:
   s=key
   if key.endswith(('.ba','.qkvz')):
    j=key.split('.')[0]+'.x';index=(x!=y).nonzero();cols=index[:,1].unique()
    if len(cols)<=4096 and torch.equal(left[j][:m],right[j][:m]):
     z=left[j][:m].double() @ params[key].index_select(0,cols.cuda()).cpu().double().T
     mask['reference']=dict(cols=len(cols),dtype=str(params[key].dtype),absmax_x=float((x[:,cols]-z).abs().max()),absmax_y=float((y[:,cols]-z).abs().max()),samples=[])
     for i,col in index[:3].tolist():
      ref=float(z[i,int((cols==col).nonzero()[0,0])])
      mask['reference']['samples'].append([i,col,float(x[i,col]),float(y[i,col]),ref])
  if key in (s,'0.core','0.attn','0.mlp','3.core','3.mlp','31.mlp','31.resid'):
   mask[key]=dict(ne=int((x!=y).sum()),max=float((x-y).abs().max()),rel=float((x-y).norm()/x.norm().clamp_min(1e-9)))
 return dict(first=s,stats=mask)
