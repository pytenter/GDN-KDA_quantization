"""Ling pilot. Native post-commit MTP logits, causal segments, native verification."""
from time import perf_counter_ns as time_ns
import torch
from runner import read,put,rows,dest,mode
from policy import limits
from v3_segments import Captures
from actions import act
import online_paper as paper
class Online:
 def __init__(self,c,cur,apply):
  self.c,self.cur,self.apply=c,cur,apply
  self.proto={};self.ext={};self.code=None;self.owner=None
  self.models=read('results/models.json')
  self.meta={r['key']:r for r in rows('results/inputs.csv')}
  self.disjoint={r['key'] for r in rows('results/extra_inputs.csv')}
  iso=read('results/isolation.json')
  assert iso['normalized_unique']==iso['ling_unique']==256 and not iso['unresolved']
  assert self.meta.keys().isdisjoint(self.disjoint)
  self.added={r['key']:r for r in rows('fixed/main.csv') if r['source']=='added96'}
 def hooks(self):
  from sglang.srt.speculative import eagle_worker_v2 as eagle
  from sglang.srt.speculative.eagle_draft_cuda_graph_runner import EAGLEDraftCudaGraphRunner as G
  from sglang.srt.models.bailing_moe_nextn import BailingMoeForCausalLMNextN as M
  # Suppress SGLang INFO printing on each runtime state switch in this worker only.
  import logging
  eagle.logger.setLevel(logging.WARNING)
  self.eagle=eagle
  D=eagle.EagleDraftWorker
  capture,df,forward,draft=G.capture_one_shape,D.draft_forward,M.forward,D.draft
  def cap(g,*a,**kw):
   self.owner=g
   try:return capture(g,*a,**kw)
   finally:self.owner=None
  def record(d,fb):
   if self.owner is not None and torch.cuda.is_current_stream_capturing():self.proto[id(self.owner)]=fb
   return df(d,fb)
  def logits(net,input_ids,positions,forward_batch):
   out=forward(net,input_ids,positions,forward_batch)
   y=out.next_token_logits
   if y is not None:
    if torch.cuda.is_current_stream_capturing() and forward_batch.forward_mode.is_draft_extend_v2():
     self.ext[self.c['ext_w']]=y
    elif self.c.get('prefilling') and self.keep:self.seed=y[-1:].clone()
   return out
  def run(d,batch):
   if not self.cur or not self.code:return draft(d,batch)
   g=d.cuda_graph_runner
   assert g is self.seg.runner and d.speculative_num_steps==15
   inp=batch.spec_info
   fb,can=eagle.prepare_for_draft(inp,d.req_to_token_pool,batch,g,d.draft_runner,1,15)
   assert can
   old=g._replay_graph
   g._replay_graph=lambda key,frame:self.chain()
   try:_,_,tokens,prob=g.execute(fb)
   finally:g._replay_graph=old
   k=self.cur['k']
   assert tokens.shape==(1,k) and prob is None
   t=time_ns() if self.detail else 0
   self.apply(self.worker,k)
   if self.detail:self.switch+=time_ns()-t
   parent=d._topk1_parents_prealloc[:1];scores=d._topk1_score_indices_prealloc[:1]
   return eagle.build_eagle_verify_input(batch,inp,parent,scores,tokens,prob,target_worker=d.target_worker,topk=d.topk,num_steps=k,num_draft_tokens=k+1,tree_mask_mode=d.tree_mask_mode,device=d.device)
  G.capture_one_shape=cap;D.draft_forward=record;M.forward=logits;D.draft=run
 def init(self,w):
  self.worker=w;self.apply(w,15);d=w.draft_worker
  self.keep=False;self.detail=False;self.preset=None
  self.seg=s=Captures(d,d.cuda_graph_runner,self.proto[id(d.cuda_graph_runner)],self.eagle,lambda:None,keep_hidden=False,depth=15).capture()
  assert set(self.ext)==set(range(2,17)),list(self.ext)
  self.answer=s.tokens.new_zeros(())
  self.price=s.values.new_zeros(15)
  self.head={m:[s.values.new_zeros(shape) for shape in [(m,),(m,),(m,15),(15,)]] for m in range(1,15)}
  self.bind(next(k for k,q in self.meta.items() if k in self.models[q['fold']]['test']))
  self.graph={};self.events={}
  for flag in (0,1):
   for cap in (4,15):
    for m in range(1,cap):
     key=cap,flag,m
     self.graph[key]=s._graph(lambda:self.decide(*key))
     if mode=='diag':
      events=[torch.cuda.Event(enable_timing=True,external=True) for _ in range(4)]
      self.events[key]=(s._graph(lambda:self.decide(*key,events)),events)
  paper.init(self)
  put(dest/'controller.json',dict(widths=sorted(self.ext),segments=len(s.graphs),observers=len(s.p_only),policies=len(self.graph),free=torch.cuda.mem_get_info()))
 def bind(self,key):
  q=self.meta[key];fold=q['fold'];band={'speed8':'8K','speed32':'32K'}[q['group']]
  model=self.models[fold]
  assert key not in self.disjoint and key not in model['train']+model['external']
  if key in self.added:
   assert all(q[c]==self.added[key][c] for c in ('fold','text_sha256','prompt_id','source','group','entropy'))
   assert not any(key in f['test'] or key in f['train'] for f in self.models.values())
  else:assert key in model['test']
  self.price.copy_(self.price.new_tensor(model['cost'][band]['charge']))
  for m,head in self.head.items():
   for v,name in zip(head,('mean','std','w','b')):
    v.copy_(v.new_tensor(model['heads'][str(m)][name]))
 def prefill(self,key,label):
  self.train_key=key
  self.label=label;self.dv=(.6,None);self.preset=None;self.code=None
  self.keep=not label.isdigit()
  if label=='C' or mode=='gate' and label=='Q':self.bind(key)
  if label.split('_')[0] in paper.RULES:assert label in self.tune
 def decide(self,cap,flag,m,probe=None):
  mu,sd,w,b=self.head[m]
  if probe:probe[0].record()
  x=self.seg.values[:,:m,0]
  p=torch.addmm(b,((x-mu)/sd).clamp(-12,12),w).sigmoid().cummin(1).values
  if probe:probe[1].record()
  val=1+p.cumsum(1)[:,m-1:cap]-self.price[m-1:cap]
  if probe:probe[2].record()
  best=val.max(1).indices[0]+m
  a=act(m,best,(flag,1))
  self.answer.copy_(best*32+a+1)
  if probe:probe[3].record()
 def chain(self):
  s=self.seg;s.start(self.seed);d=s.draft
  self.cur['actions']=[]
  if self.preset is not None:
   k=self.preset
   if mode=='collect':self.x=[]
   for m in range(1,k):
    s.stage(m,m+1)
    if mode=='collect':self.x.append(s.carry[0].clone())
  elif self.code in paper.RULES:k=paper.run(self)
  else:
   cap,flag=limits(self.code)
   for m in range(1,cap):
    key=cap,flag,m
    if self.detail:
     begin,end=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
     begin.record()
    s.p_only[m-1].replay()
    if self.detail:
     end.record()
     g,ev=self.events[key];g.replay();t=time_ns()
    else:self.graph[key].replay()
    word=int(self.answer.item())
    if self.detail:self.taps.append((time_ns()-t,begin,end,ev))
    best,a=divmod(word,32);a-=1
    self.cur['actions'].append([m,best,a])
    if a>0:
     k=a;s.stage(m,k);break
    assert a==-1 and best>=m+2
    s.stage(m,m+1)
   else:raise RuntimeError('missing lock')
  self.cur['k']=k
  return d._topk1_parents_prealloc[:1],d._topk1_score_indices_prealloc[:1],s.tokens[:,:k].contiguous(),None
 def arm(self,label):
  self.code=label.split('_')[0] if not label.isdigit() else None
  k=15 if self.code else int(label)
  if self.detail:self.switch=0;self.taps=[];t=time_ns()
  self.apply(self.worker,k)
  if self.detail:self.switch+=time_ns()-t
 def next(self,result,k):
  self.seed=self.ext[k+1].index_select(0,(result.accept_lens.long()-1).reshape(-1))
 def timings(self):
  return [dict(read_ns=t,feature_ms=a.elapsed_time(b),predict_ms=e[0].elapsed_time(e[1]),cost_ms=e[1].elapsed_time(e[2]),decision_ms=e[2].elapsed_time(e[3])) for t,a,b,e in self.taps]
