"""Width-specific native graphs via SGLang's existing SpecRuntimeState API.
Paired-fork structure follows paired_deep.py. No learned depth controller.
"""
import os,json
from functools import wraps
from collections import defaultdict,Counter
from time import perf_counter_ns
from runner import block,mode,ring,dest,put,read
def install():
 import torch
 import grouped
 from sglang.srt.managers.scheduler import Scheduler
 from sglang.srt.speculative import eagle_utils,eagle_worker_common as common
 from sglang.srt.speculative.adaptive_runtime_state import SpecRuntimeState
 from sglang.srt.speculative.eagle_worker_v2 import EAGLEWorkerV2 as Worker,EagleDraftWorker as Draft
 from sglang.srt.speculative.eagle_draft_cuda_graph_runner import EAGLEDraftCudaGraphRunner
 from sglang.srt.speculative.eagle_draft_extend_cuda_graph_runner import EAGLEDraftExtendCudaGraphRunner
 from sglang.kernels.ops.attention.fla import kda_replayssm_spec_decode as replay
 from sglang.srt.layers.attention.linear.kda_backend import KDAAttnBackend
 from sglang.srt.models.bailing_moe_nextn import BailingMoeForCausalLMNextN
 if mode in ('quality','fixed-speed','timing-probe'):
  import quality_probe as qa
  import quality_taps as taps
  taps.watch_load(BailingMoeForCausalLMNextN)
 if block in ('B','N3T'):grouped.install()
 else: assert block=='N3'
 reserve=eagle_utils.get_alloc_reserve_per_decode
 if ring:eagle_utils.get_alloc_reserve_per_decode=lambda:max(32,reserve())
 states={};records=defaultdict(list);current={};captured=Counter();control={};maximum=15 if ring else 3
 import extend_route
 extend_route.install(control,current)
 if mode in ('locate','micro','cross','timing-probe'):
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
  if mode=='service':
   import service_taps;service_taps.install(d,control)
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
  if mode=='quality':qa.save_proposal(control,info)
  if mode=='service' and not (dest/(control['serv']+'.proposal')).exists():torch.save(info.draft_token.clone().cpu(),dest/(control['serv']+'.proposal'))
  forced=control.get('force')
  if forced is not None:info.draft_token.copy_(forced.view_as(info.draft_token))
  if control.get('inspect'):
   control['proposed']=info.draft_token.clone();control['positions']=info.positions.clone()
  result=verify(self,b,*a,**kw)
  if control.get('inspect'):
   control['scores']=result.logits_output.next_token_logits.clone()
   if mode=='inspect' and control.get('sample_layers'):
    import layers
    control['fresh_taps']=layers.get(w)
    assert torch.equal(control['fresh_taps']['target.logits'],control['scores'].cpu())
  assert result.logits_output.next_token_logits.shape[0]==w
  current['w']=w
  return result
 Worker.verify=v
 def launch(worker,b,*a,**kw):
  k=worker.speculative_num_steps
  current.clear();current.update(k=k,draft=0,extend=0,fold=0)
  try:
   result=native(worker,b,*a,**kw)
   g=worker.target_worker.model_runner.decode_cuda_graph_runner
   assert result.can_run_cuda_graph and g.raw_num_token==k+1 and int(result.speculative_num_draft_tokens)==k+1
   assert current['draft']==int(k>1) and current['extend']==1 and current['fold']==int(ring),current
   assert current['ext_w']==k+1
   result.p2=dict(current,graph=id(g),rows=g.raw_num_token)
   return result
  finally:current.clear()
 def start(worker,b,*a,**kw):
  if len(b.reqs)!=1 or not b.reqs[0].rid.startswith('p2:'):return native(worker,b,*a,**kw)
  rid=b.reqs[0].rid;_,key,label,tag=rid.split(':')
  if b.forward_mode.is_extend() or b.is_extend_in_batch:
   control['prefilling']=True
   if mode=='service':control['serv']=key
   try:
    result=native(worker,b,*a,**kw)

    return result
   finally:control['prefilling']=False
  i=len(records[rid])
  k=int(label) if label.isdigit() else int(label.split('-')[i%len(label.split('-'))])
  if mode in ('locate','micro','cross','timing-probe') and tag=='micro':
   from micro import probe
   probe(worker,b,a,kw,control,apply,launch,key,i)
  if mode in ('fork','pilot','audit','inspect','confirm'):
   from branches import trial
   trial(worker,b,a,kw,control,apply,launch,key,i,tag)
  if mode=='quality':k=qa.stage(worker,b,a,kw,control,apply,launch,key,i)
  apply(worker,k)
  probe=mode=='timing-probe' and tag=='events'
  if probe:
   from telemetry import new_events,collect
   control['clock']=new_events()
   control['clock']['whole'][0].record()
  ts=perf_counter_ns()
  out=launch(worker,b,*a,**kw)
  if probe:
   ev=control.pop('clock')
   ev['whole'][1].record()
   ev['whole'][1].synchronize()
   out.p2['gpu']=collect(ev)
  if mode=='quality':qa.committed(control,key,out)
  out.p2['interval_ns']=perf_counter_ns()-ts
  if mode in ('fork','pilot') and tag=='rebuild':
   control['start_score']=control['extend_scores'].index_select(0,(out.accept_lens-1).long()).clone().reshape(-1)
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
   put(dest/('trace-'+rid+'.json'),dict(rounds=v,peak=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved()))
  extend_route.save()
  records.clear()
  return out
 Scheduler.get_internal_state=flush
