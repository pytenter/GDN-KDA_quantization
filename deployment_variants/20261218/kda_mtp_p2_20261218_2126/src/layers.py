"""Only in diagnostic graphs. Keep cloned tensors before the draft reuses graph storage."""
import torch
from pathlib import Path
from runner import dest
taps={};w=0
def install():
 from sglang.srt.models.bailing_moe_v3 import BailingMoeV3ForCausalLM as M
 init=M.__init__;fwd=M.forward
 def constructor(self,*a,**kw):
  init(self,*a,**kw)
  for name,m in self.named_modules():
   if not name.startswith('model.layers.'):continue
   z=name.split('.')
   if not z[2].isdigit():continue
   layer=int(z[2])
   if len(z)>3 and (layer>4 or len(z)>6):continue
   def watch(m,x,y,n=name):
    if w==0:return
    v=y[0] if isinstance(y,(tuple,list)) and y else y
    if torch.is_tensor(v) and v.numel()<=w*16384 and v.numel()%w==0 and v.numel()>0:
     taps[w][n]=v.reshape(w,-1).clone()
   m.register_forward_hook(watch)
 def forward(self,input_ids,positions,forward_batch,*a,**kw):
  global w
  if not torch.cuda.is_current_stream_capturing():return fwd(self,input_ids,positions,forward_batch,*a,**kw)
  w=len(input_ids);taps[w]={}
  try:
   result=fwd(self,input_ids,positions,forward_batch,*a,**kw)
   taps[w]['target.logits']=result.next_token_logits.clone()
   return result
  finally:w=0
 M.__init__=constructor;M.forward=forward
def get(width):
 return {s:v.detach().cpu() for s,v in taps[width].items()}
def compare(x,y,n):
 rows=[]
 for key,v in x.items():
  if key not in y:continue
  a=v[:n].float();b=y[key][:n].float()
  if a.shape!=b.shape:continue
  if not torch.isfinite(a).all() or not torch.isfinite(b).all():
   rows.append(dict(layer=key,nonfinite=True));continue
  if not torch.equal(a,b):
   d=a-b
   rows.append(dict(layer=key,first_row=int(torch.where(d.ne(0).any(-1))[0][0]),count=int((d!=0).sum()),max_abs=float(d.abs().max()),rel=float(d.norm()/a.norm().clamp_min(1e-12))))
 return dict(common=len(set(x)&set(y)),changes=len(rows),early=rows[:4],final=rows[-1:] or None)
