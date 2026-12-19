"""Instrumentation only in diagnostic processes. Timed branches have no extra events."""
from functools import wraps
import torch
def instrument(control):
 from sglang.srt.speculative import eagle_worker_common as cm
 from sglang.srt.speculative.eagle_worker_v2 import EagleDraftWorker
 from sglang.srt.managers.tp_worker import TpModelWorker
 def watch(cls,key,stage):
  old=getattr(cls,key)
  @wraps(old)
  def op(*a,**kw):
   e=control.get('clock')
   if e is None or (stage=='target' and not kw.get('is_verify')):return old(*a,**kw)
   first,last=e[stage];first.record();r=old(*a,**kw);last.record()
   return r
  setattr(cls,key,op)
 for owner,name,stage in [(EagleDraftWorker,'draft','proposal'),(TpModelWorker,'forward_batch_generation','target'),(cm,'eagle_sample','accept'),(cm,'commit_mamba_states_after_verify','commit'),(EagleDraftWorker,'_draft_extend_for_decode','extend')]:watch(owner,name,stage)
def new_events():
 return {k:(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)) for k in ('proposal','target','accept','commit','extend','whole')}
def collect(ev):
 return {s:dict(ms=a.elapsed_time(b),begin=ev['whole'][0].elapsed_time(a),end=ev['whole'][0].elapsed_time(b)) for s,(a,b) in ev.items()}
def features(logits,chain):
 t=logits.float();logp=t.log_softmax(-1);p=logp.exp();values=t.topk(2,-1).values
 chosen=logp.gather(1,chain.view(-1,1).long()).squeeze(1)
 fields=torch.stack([chosen.exp(),p.amax(-1),-torch.special.xlogy(p,p).sum(-1),values[:,0]-values[:,1],chosen.cumsum(0)],1)
 assert torch.isfinite(fields).all()
 return [dict(m=i+1,chosen=r[0],max_probability=r[1],entropy=r[2],margin=r[3],cumulative_logp=r[4]) for i,r in enumerate(fields.tolist())]
def collect_draft(c):
 """Use a separate graph only for untimed feature branches, and retain
 the existing graph tensor for k3 seed rows until each real round ends."""
 from sglang.srt.models.bailing_moe_nextn import BailingMoeForCausalLMNextN as M
 from sglang.srt.speculative.eagle_worker_v2 import EagleDraftWorker as D
 old=M.forward; draft=D.draft_forward
 def watch(self,*a,**kw):
  c['idx']=0
  return draft(self,*a,**kw)
 D.draft_forward=watch
 def forward(self,input_ids,positions,forward_batch):
  result=old(self,input_ids,positions,forward_batch)
  y=result.next_token_logits
  if y is None:return result
  if forward_batch.forward_mode.is_decode():
   if c.get('capture_features') and torch.cuda.is_current_stream_capturing():
    i=c['idx'];c['idx']+=1
    if i==0:c['draft_logits']=y.new_empty((14,y.shape[-1]))
    c['draft_logits'][i].copy_(y.reshape(-1))
  elif torch.cuda.is_current_stream_capturing():
   if c['w']==4:c['extend_scores']=y
  elif c.get('prefilling'):
   c['start_score']=y[-1].clone()
  return result
 M.forward=forward
