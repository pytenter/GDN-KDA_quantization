"""Capture only the post-final-norm input to the real target head, including graph replay."""
from runner import dest
import torch
class Capture:
 def install(self,model):
  self.h=torch.empty(4096,1536,device='cuda',dtype=torch.bfloat16)
  self.pos=torch.empty(4096,device='cuda',dtype=torch.long)
  self.tok=torch.empty_like(self.pos)
  self.best=torch.empty(1,device='cuda',dtype=torch.long)
  self.parts={}
  def hook(mod,a,kw,y):
   if isinstance(y,tuple): y=y[0]
   n=len(y)
   if not n:return
   self.n=n;self.pos[:n].copy_(kw['positions'].flatten())
   self.tok[:n].copy_(kw['input_ids'].flatten())
   self.h[:n].copy_(y)
  def logits(mod,a,y):
   if y.next_token_logits is not None and y.next_token_logits.numel():
    self.best.copy_(y.next_token_logits[-1:].argmax(-1))
  model.model.register_forward_hook(hook,with_kwargs=True)
  model.logits_processor.register_forward_hook(logits)
 def before(self,b):
  self.rid=b.reqs[0].rid if len(b.reqs)==1 and b.reqs[0].rid.startswith('p2:') else None
  self.n=1 if b.forward_mode.is_decode() else 0
 def after(self):
  if self.rid:
   n=self.n;assert 0<n<=4096
   self.parts.setdefault(self.rid,[]).append((self.tok[:n].clone(),self.pos[:n].clone(),self.h[:n].clone(),self.best.clone()))
 def flush(self):
  for rid,a in self.parts.items():
   torch.save([torch.cat(v).cpu() for v in zip(*a)],dest/(rid+'.features'))
  self.parts.clear()
cap=Capture()
