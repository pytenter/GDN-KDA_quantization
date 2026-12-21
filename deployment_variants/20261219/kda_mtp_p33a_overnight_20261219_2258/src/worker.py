"""Width-specific native graphs via SGLang's existing SpecRuntimeState API.
P3 adds causal MTP segmentation and KDA out-of-fold controllers.
"""
import os,json
from functools import wraps
from collections import defaultdict,Counter
from time import perf_counter_ns
from runner import block,mode,ring,dest,put,read
def install():
 import torch
 import grouped,hidden33,ledger
 from sglang.srt.managers.scheduler import Scheduler
 from sglang.srt.speculative import eagle_utils,eagle_worker_common as common
 from sglang.srt.speculative.adaptive_runtime_state import SpecRuntimeState
 from sglang.srt.speculative.eagle_worker_v2 import EAGLEWorkerV2 as Worker,EagleDraftWorker as Draft
 from sglang.srt.speculative.eagle_draft_cuda_graph_runner import EAGLEDraftCudaGraphRunner
 from sglang.srt.speculative.eagle_draft_extend_cuda_graph_runner import EAGLEDraftExtendCudaGraphRunner
 from sglang.kernels.ops.attention.fla import kda_replayssm_spec_decode as replay
 from sglang.srt.layers.attention.linear.kda_backend import KDAAttnBackend
 from sglang.srt.models.bailing_moe_nextn import BailingMoeForCausalLMNextN
 if block in ('B','N3T'):grouped.install()
 else: assert block=='N3'
 reserve=eagle_utils.get_alloc_reserve_per_decode
 if ring:eagle_utils.get_alloc_reserve_per_decode=lambda:max(32,reserve())
 states={};records=defaultdict(list);current={};captured=Counter();control={};maximum=15 if ring else 3
 import extend_route
 extend_route.install(control,current)
 if mode in ('locate','micro','cross','trace32','paired32','combo32','probe','opt','closed'):
  from telemetry import instrument
  instrument(control)
 if mode in ('fork','pilot'):
  from telemetry import instrument,collect_draft
  instrument(control);collect_draft(control)
 chain=Draft._rebuild_topk1_chain_buffers
 def rebuild(d):
  if not hasattr(d,'_p2_chains'):d._p2_chains={}
  k=d.speculative_num_steps
  if k not in d._p2_chains:
   chain(d);d._p2_chains[k]=(d._topk1_parents_prealloc,d._topk1_score_indices_prealloc)
  else:d._topk1_parents_prealloc,d._topk1_score_indices_prealloc=d._p2_chains[k]
 Draft._rebuild_topk1_chain_buffers=rebuild
 old=KDAAttnBackend._forward_target_verify
 @wraps(old)
 def see_kda(self,*a,**kw):
  out=old(self,*a,**kw)
  if torch.cuda.is_current_stream_capturing():captured[control['w']]+=1
  return out
 KDAAttnBackend._forward_target_verify=see_kda
 control['w']=maximum+1
 init=Worker.init_cuda_graphs
 def apply(worker,k):
  assert k in states
  if control.get('features'):
   assert k==15
   if worker.speculative_num_steps==15:worker.apply_runtime_state(states[3])
   worker.apply_runtime_state(control['feature_graph'])
  else:worker.apply_runtime_state(states[k])
  assert worker.adaptive_controller is None and worker.speculative_num_steps==k and worker.speculative_num_draft_tokens==k+1
 from controller import Online
 online=Online(control,current,apply)
 online.hooks()
 def graphinit(self,*args,**kw):
  init(self,*args,**kw)
  d=self.draft_worker;t=self.target_worker.model_runner
  from evidence import loaded
  loaded(t.model,d.draft_runner.model)
  name=type(d.draft_runner.model).__name__
  assert 'Bailing' in name and 'NextN' in name,name
  assert self.topk==1 and self.speculative_num_steps==maximum and self.adaptive_controller is None
  states[maximum]=SpecRuntimeState(maximum,maximum+1,d.draft_attn_backend,d.cuda_graph_runner,t.attn_backend,t.decode_cuda_graph_runner,d.draft_extend_attn_backend,d.cuda_graph_runner_for_draft_extend)
  if ring:
   for k in range(1,maximum):
    control['w']=k+1
    states[k]=self.build_adaptive_runtime_state(k,k+1,cuda_graph_bs=[1])
    print('P2 CAPTURE',k,torch.cuda.mem_get_info(),flush=True)
  ids={k:id(s.target_graph_runner) for k,s in states.items()}
  assert all(s.target_graph_runner is not None and s.cuda_graph_runner_for_draft_extend is not None and (k==1 or s.cuda_graph_runner is not None) for k,s in states.items())
  assert len(set(ids.values()))==len(states)
  put(dest/'graphs.json',dict(states=ids,kda_captures=captured,model=name,grouped=sorted(grouped.WIDTHS),splits=16 if block!='N3' else None,mem=torch.cuda.mem_get_info()))
  if block!='N3':assert grouped.WIDTHS=={(k+1,l) for k in states for l in range(3,24,4)},grouped.WIDTHS
  assert all(captured[k+1]>=18 for k in states),captured
  if mode in ('fork','pilot'):
   control.update(capture_features=True,w=16)
   previous=grouped.METRICS.get(16)
   control['feature_graph']=self.build_adaptive_runtime_state(15,16,cuda_graph_bs=[1])
   assert control['draft_logits'].shape[0]==control['idx']==14
   grouped.METRICS[16]=previous
   control['capture_features']=False
  online.init(self)
  import ahead
  ahead.setup(online,states)
  # One tiny device copy in every online arm. Host export only after streaming has ended.
  if mode=='closed':
   online.journal=online.seg.values.new_zeros((4096,2,8))
   online.blank=online.seg.values.new_zeros((2,8))
  from joint_check import route
  from joint_check import METHODS
  online.routes={m:route(m) for m in METHODS}
  extend_route.save()
  print('P2 READY',sorted(states),flush=True)
 Worker.init_cuda_graphs=graphinit
 def observe(cls):
  fn=cls.execute
  def execute(self,b,*a,**kw):
   x=fn(self,b,*a,**kw)
   if current:current['extend' if cls is EAGLEDraftExtendCudaGraphRunner else 'draft']+=1
   return x
  cls.execute=execute
 observe(EAGLEDraftCudaGraphRunner);observe(EAGLEDraftExtendCudaGraphRunner)
 fold=replay.commit_kda_replayssm_after_verify
 def commit(*a,**kw):
  if current:current['fold']+=1
  return fold(*a,**kw)
 replay.commit_kda_replayssm_after_verify=commit
 native=Worker.forward_batch_generation;verify=Worker.verify;process=Scheduler.process_batch_result;status=Scheduler.get_internal_state
 def v(self,b,*a,**kw):
  if not current:return verify(self,b,*a,**kw)
  info=b.spec_info;w=current['k']+1
  assert info.draft_token_num==w and info.draft_token.numel()==w
  if control.get('features'):control['feature_chain']=info.draft_token.clone()
  def preview(obj,width):
   assert obj.draft_token_num==width==obj.draft_token.numel()
   forced=control.get('force')
   if forced is not None:obj.draft_token.copy_(forced.flatten()[:width].view_as(obj.draft_token))
   if control.get('inspect'):
    control['proposed']=obj.draft_token.clone();control['positions']=obj.positions.clone()
  preview(info,w)
  if online.pending:
   import ahead
   result=ahead.verify(online,verify,self,b,a,kw,preview)
   w=current['k']+1
  else:result=verify(self,b,*a,**kw)
  assert current['target_launch']==w and not online.pending
  if control.get('inspect'):
   control['scores']=result.logits_output.next_token_logits.clone()
   if mode=='inspect' and control.get('sample_layers'):
    import layers
    control['fresh_taps']=layers.get(w)
    assert torch.equal(control['fresh_taps']['target.logits'],control['scores'].cpu())
  assert result.logits_output.next_token_logits.shape[0]==w
  current['w']=w
  hidden33.keep(online,result,w)
  return result
 Worker.verify=v
 def launch(worker,b,*a,**kw):
  k=worker.speculative_num_steps
  current.clear();current.update(k=k,draft=0,extend=0,fold=0)
  try:
   result=native(worker,b,*a,**kw)
   k=current['k']
   tr=control.get('line')
   if tr:tr.mark('extended')
   if online.keep:online.next(result,k)
   if tr:tr.mark('seed')
   g=worker.target_worker.model_runner.decode_cuda_graph_runner
   assert result.can_run_cuda_graph and g.raw_num_token==k+1 and int(result.speculative_num_draft_tokens)==k+1
   assert current['draft']==int(k>1 or online.code is not None) and current['extend']==1 and current['fold']==int(ring),current
   assert current['ext_w']==k+1
   assert not online.pending and online.saved is None and online.forced is None
   result.p2=dict(current,graph=id(g),rows=g.raw_num_token)
   return result
  finally:current.clear()
 def start(worker,b,*a,**kw):
  if len(b.reqs)!=1 or not b.reqs[0].rid.startswith('p2:'):return native(worker,b,*a,**kw)
  rid=b.reqs[0].rid;_,key,label,tag=rid.split(':')
  if b.forward_mode.is_extend() or b.is_extend_in_batch:
   if mode in ('natural','closed') and control.get('measure_rid')!=rid:
    control['measure_rid']=rid
    torch.cuda.reset_peak_memory_stats()
   assert not online.pending and online.saved is None and online.forced is None and online.preset is None
   if mode=='closed':
    method=tag.split('-')[0]
    online.want_t=hidden33.use_t(method)
    if online.routes[method][1]:
     from decision import bind
     bind(online,key)
   else:online.want_t=True
   online.prefill(key,label)
   control['prefilling']=True
   try:
    pre=native(worker,b,*a,**kw)
    if ledger.align:
     online.source.update(logit=pre.logits_output.next_token_logits[-1].clone(),id=int(pre.next_token_ids.flatten()[-1]))
    return pre
   finally:control['prefilling']=False
  i=len(records[rid])
  if mode=='closed':
   method=tag.split('-')[0]
   assert not online.pending and online.saved is None and online.preset is None and online.forced is None
   online.preset,online.adaptive,online.arm_id=online.routes[method]
   if online.adaptive is not None:
    from decision import bind
    bind(online,key)
   try:
    online.arm(label)
    result=launch(worker,b,*a,**kw)
    acts=result.p2['actions']
    if acts:
     end=acts[-1][0]
     online.journal[i,:end].copy_(online.seg.values[0,:end])
    else:online.journal[i].copy_(online.blank)
    return result
   finally:
    online.preset=None;online.adaptive=None;online.arm_id='A';online.stagepoint=''
  if tag=='prefillwarm':
   online.preset=2;online.arm(label)
   try:return launch(worker,b,*a,**kw)
   finally:online.preset=None
  if tag in ('scan','branch','both','smoke','probe','opt','cup'):
   from short import step
   return step(worker,b,a,kw,control,online,launch,key,i,tag,records[rid])
  if tag in ('audit','time') and i in (0,3,7):
   from checks import trial
   trial(worker,b,a,kw,control,online,launch,key,i,tag)
  if mode=='collect':online.preset=15
  elif label=='Q':online.preset=(1,2,3,4,15)[i%5]
  online.arm(label)
  out=launch(worker,b,*a,**kw)
  if mode=='collect':
   seg=online.seg
   assert torch.equal(seg.tokens.flatten(),seg.logits.argmax(-1))
   out.p2['prob']=seg.logits.softmax(-1).amax(-1).tolist()
  online.preset=None
  return out
 Worker.forward_batch_generation=start
 def done(s,b,o,*a,**kw):
  if len(b.reqs)!=1 or not hasattr(o,'p2'):return process(s,b,o,*a,**kw)
  r=b.reqs[0];n=len(r.output_ids_through_stop)
  x=process(s,b,o,*a,**kw)
  after=len(r.output_ids_through_stop)
  if after>n:
   l,=o.num_correct_drafts_per_req_cpu
   records[r.rid].append(dict(o.p2,L=int(l),before=n,N=after-n,logical=int(l)+1))
  return x
 Scheduler.process_batch_result=done
 def flush(s,*a,**kw):
  out=status(s,*a,**kw)
  for rid,v in records.items():
   if mode=='closed' and v:
    from joint_check import unpack
    assert len(records)==1
    for r,log in zip(v,online.journal[:len(v)].tolist(),strict=True):
     r['obs'],r['values']=unpack(log,r['actions'])
     if rid.split(':')[-1].split('-')[0].endswith(('_H1','_H2')):r['obs']=[]
   put(dest/('trace-'+rid+'.json'),dict(rounds=v,peak=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved()))
  extend_route.save()
  records.clear()
  return out
 Scheduler.get_internal_state=flush
