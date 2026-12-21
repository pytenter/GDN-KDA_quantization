"""Short real NEXTN prefill only, no attachment to the main timing/quality graphs."""
from runner import dest
import torch
def install(d,control):
 net=d.draft_runner.model
 body=net.model;w={}
 def tap(mod,a,out):
  if control.get('prefilling'):
   w[control['name_for_hook'][id(mod)]]=(out[0] if isinstance(out,tuple) else out).detach().clone()
 def pre_norm(mod,a):
  if control.get('prefilling'):
   w['pre_norm']=(a[0] if len(a)<2 or a[1] is None else a[0]+a[1]).clone()
 def before(mod,a):
  if control.get('prefilling'):
   w.clear()
   ids,pos,fb=a[:3]
   w['ids']=ids.clone();w['pos']=pos.clone()
   w['h']=fb.spec_info.hidden_states.clone()
   w['loc']=fb.out_cache_loc.clone()
   w['positions_at_write']=fb.positions.clone()
 def after(mod,a,out):
  if control.get('prefilling'):
   fb=a[2]
   b=d.draft_runner.token_to_kv_pool
   k,v=b.get_kv_buffer(0)
   ix=w['loc'].long()
   w['k']=k[ix].clone();w['v']=v[ix].clone()
   w['logits']=out.next_token_logits.clone()
   att=body.decoder.attention
   w['rope']={i:str(getattr(att,i,None)) for i in ['scaling','rope_theta','rope_scaling','layer_id']}
   rope=getattr(att,'rotary_emb',None)
   if rope is not None and hasattr(rope,'cos_sin_cache'):w['cache']=rope.cos_sin_cache[:4096].clone()
   torch.save({n:x.detach().cpu() if isinstance(x,torch.Tensor) else x for n,x in w.items()},dest/(control['serv']+'.pt'))
 control['name_for_hook']={}
 for name,m in [('enorm',body.enorm),('hnorm',body.hnorm),('fuse',body.eh_proj),('normalized',body.final_layernorm),('layer_input',body.decoder.input_layernorm)]:
  control['name_for_hook'][id(m)]=name;m.register_forward_hook(tap)
 body.final_layernorm.register_forward_pre_hook(pre_norm)
 # The engine calls .forward directly. Standard Module hooks on the outer module would be bypassed.
 original=net.forward
 def forward(input_ids,positions,forward_batch,*a,**kw):
  args=(input_ids,positions,forward_batch)
  before(net,args)
  out=original(*args,*a,**kw)
  after(net,args,out)
  return out
 net.forward=forward
 from shutil import copyfile
 copyfile(__file__,dest/'loaded_service_taps.py')
