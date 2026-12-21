"""Post-commit NEXTN only. The native forward_extend still owns the KV store.
Instrumented graphs and wall graphs have different keys, even on the same runner."""
import os
from dataclasses import replace
from collections import Counter
from runner import mode,dest,put
import torch
MIX=mode in ('micro','cross')
TRACE=MIX or mode=='locate'
DEFAULT=int(os.getenv('P26_SPLITS','0'))
CAP={};PROBES={};HITS=Counter()
def install(c,current):
 from sglang.srt.layers.attention.triton_backend import TritonAttnBackend as T
 from sglang.srt.speculative.eagle_draft_extend_cuda_graph_runner import EAGLEDraftExtendCudaGraphRunner as G
 from sglang.srt.models.bailing_moe_nextn import BailingMoeForCausalLMNextN as Net
 base=G.capture_one_shape; key=G._make_graph_key; play=G._replay_graph
 qf=T._forward_extend_unified
 c['variant']=(DEFAULT,'wall')
 def label():
  s,t=c.get('make') or c['variant']
  return f'p26-{s}-{t}'
 def graphkey(self,*a,**kw):return replace(key(self,*a,**kw),variant_label=label())
 def capture(self,size,*args,**kw):
  w=self.captured_req_width
  assert size==1 and 2<=w<=16
  routes=[DEFAULT]
  if MIX and (mode=='cross' or w<=6):routes=[0,8,16,32]
  for s in routes:
   for t in (['wall','check','event'] if TRACE and (w<=6 or mode=='cross') else ['wall']):
    c['make']=(s,t);c['ext_w']=w
    try:base(self,size,*args,**kw)
    finally:c.pop('make',None)
    assert (w,s,t) in CAP,(w,s,t)
 def replay(self,k,b):
  a=b.input_ids.numel();v=(a,*c['variant'])
  assert a==self.captured_req_width and k.variant_label==label() and v in CAP and b.batch_size==1
  y=play(self,k,b)
  if current:
   current.update(ext_w=a,ext_split=v[1],ext_graph=label())
   HITS[v]+=1
   if v[2]=='check':c['after']=y.next_token_logits.clone()
  return y
 G.capture_one_shape=capture;G._make_graph_key=graphkey;G._replay_graph=replay
 def mark(n):
  if 'make' in c and c['make'][1]=='event' and torch.cuda.is_current_stream_capturing():
   idx=(c['ext_w'],*c['make'])
   ev=torch.cuda.Event(enable_timing=True,external=True)
   PROBES.setdefault(idx,{})[n]=ev;ev.record()
 if TRACE:
  # Child module timings in separately captured diagnostic variants only.
  orig=Net.forward
  def network(self,*args,**kw):
   if not c.get('make') or c['make'][1]!='event':return orig(self,*args,**kw)
   layers=[(self.model.decoder,'decoder'),(self.model,'body')]
   for name,mod in self.model.decoder.named_children():
    if 'att' in name or name in ('mlp','feed_forward','moe'):layers.append((mod,name))
   hooks=[]
   for m,n in layers:
    hooks+=[m.register_forward_pre_hook(lambda *_,i=n:mark(i+'_0')),m.register_forward_hook(lambda *_,i=n:mark(i+'_1'))]
   mark('model_0')
   try:return orig(self,*args,**kw)
   finally:
    mark('model_1')
    for h in hooks:h.remove()
  Net.forward=network
  save=T._set_kv_buffer
  def write(self,*a,**kw):
   if not self.is_draft_runner or not c.get('make'):return save(self,*a,**kw)
   mark('write_0');o=save(self,*a,**kw);mark('write_1');return o
  T._set_kv_buffer=write
 def dispatch(self,q,o,layer,b,causal,logits_soft_cap,sinks,score_mod=None,aux_tensors=None):
  def old():return qf(self,q,o,layer,b,causal,logits_soft_cap,sinks,score_mod=score_mod,aux_tensors=aux_tensors)
  if not self.is_draft_runner or not b.forward_mode.is_draft_extend_v2():return old()
  if 'make' not in c:
   assert not current,'eager postcommit fallback'
   return old()
  w=c['ext_w'];s,t=c['make'];idx=(w,s,t);m=self.forward_metadata
  kb,vb=self.token_to_kv_pool.get_kv_buffer(layer.layer_id)
  ptr,ind,qo=m.kv_indptr,m.kv_indices,m.qo_indptr
  tail=m.out_cache_loc_full_physical if m.out_cache_loc_full_physical is not None else b.out_cache_loc
  meta=dict(q=list(q.shape),k=list(kb.shape),v=list(vb.shape),dtype=str(q.dtype),width=w,tail=tail.numel(),scale=float(layer.scaling),layer=layer.layer_id,det=self.enable_deterministic,page=self.page_size,mla=self.use_mla,causal=causal,split=s,workspace=w*16*s*513*4,entry='TritonAttnBackend._forward_extend_unified')
  assert self.enable_deterministic and self.use_mla and self.page_size==self.dcp_size==self.topk==1 and causal,meta
  assert layer.k_scale is layer.v_scale is score_mod is aux_tensors is sinks is None and not logits_soft_cap and layer.sliding_window_size in (None,-1),meta
  assert q.numel()==w*16*576 and tail.numel()==w and q.dtype==kb.dtype==vb.dtype==torch.bfloat16 and layer.layer_id==0,meta
  cap=torch.cuda.is_current_stream_capturing()
  if cap:CAP[idx]=meta
  mark('mla_0')
  if s==0:out=old()
  else:
   from draft_mla import solve
   out,lse=solve(q,kb,vb,o,ptr,ind,tail,layer.scaling,w,s,mark if t=='event' else None)
  mark('mla_1')
  if cap and t=='check':
   PROBES[idx]=dict(q=q.clone(),out=out.clone(),kb=kb,ptr=ptr[:2],ind=ind,tail=tail,qo=qo[:2],positions=b.positions.clone(),ext=b.extend_seq_lens,scale=float(layer.scaling),lse=lse.clone() if s else None)
  return out
 T._forward_extend_unified=dispatch
def save():
 put(dest/'draft-route.json',dict(captures={str(k):v for k,v in CAP.items()},hits={str(k):v for k,v in HITS.items()}))
def events(w,s):
 e=PROBES[w,s,'event']
 return {a[:-2]:x.elapsed_time(e[a[:-2]+'_1']) for a,x in e.items() if a.endswith('_0')}
