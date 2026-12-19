"""Short-chain staging on one request, one stream.

H waits after building the chain, M waits after the attention plan, O waits
immediately before Graph replay. All use the original, unpadded target graphs.
An expansion abandons only unlaunched scratch metadata, never a model forward.
"""
import torch
from copy import copy
class Expand(Exception):pass

def setup(on,states):
 from sglang.srt.speculative import eagle_worker_common as cm
 w=on.worker
 assert w.plan_stream is None and w.topk==1
 on.pending=False
 on.cpu_word=torch.empty_like(on.answer,device='cpu',pin_memory=True)
 on.fence=torch.cuda.Event()
 on.fence.record()
 on.stagepoint=''
 on.saved=None
 t=w.target_worker.model_runner
 assert t.canary_manager is None and t.msprobe_debugger is None
 old=cm.eagle_prepare_for_verify
 def plan(*args,**kw):
  res=old(*args,**kw)
  if on.pending:
   assert res[1]
   if on.stagepoint=='M':resolve(on)
  return res
 cm.eagle_prepare_for_verify=plan
 def install(backend):
  old=backend.replay
  def gate(*args,**kw):
   if on.pending:
    assert on.stagepoint=='O'
    resolve(on)
   if on.cur:
    width=t.decode_cuda_graph_runner.raw_num_token
    assert width==on.cur['k']+1 and 'target_launch' not in on.cur
    on.cur['target_launch']=width
   return old(*args,**kw)
  backend.replay=gate
 seen=set()
 for st in states.values():
  backend=st.target_graph_runner.backend
  if id(backend) not in seen:install(backend);seen.add(id(backend))

def queue(on):
 assert not on.pending
 on.cpu_word.copy_(on.answer,non_blocking=True)
 on.fence.record()
 on.pending=True;on.stagepoint=on.arm_id
 # Three verify positions are prepared on a scratch batch, never executed
 # before go is known. This is not an unconditional third draft.
 return 2

def resolve(on):
 assert on.pending
 on.fence.synchronize()
 go=int(on.cpu_word.item())
 assert go in (0,1)
 k=on.forced if on.forced is not None else 2+go
 on.pending=False
 on.cur['actions'].append([2,go,k])
 on.cur['decision_at']=on.stagepoint
 if k==3:raise Expand()

def verify(on,original,w,b,a,kw,preview):
 assert on.pending and on.cur['k']==2
 model=w.target_worker.model_runner
 previous=model.forward_pass_id
 shadow=copy(b)
 assert not b.has_grammar and not b.return_logprob
 try:
  if on.stagepoint=='H':resolve(on)
  answer=original(w,shadow,*a,**kw)
  assert not on.pending and on.cur['target_launch']==3
  # Only export the accepted verify batch. No request/pool allocation is
  # performed in eagle_prepare_for_verify in the frozen no_buffer variant.
  for field in ('input_ids','out_cache_loc','out_cache_loc_dsv4','forward_mode'):
   setattr(b,field,getattr(shadow,field))
  return answer
 except Expand:
  assert not on.pending and 'target_launch' not in on.cur and on.cur['fold']==0
  if on.stagepoint=='O':
   assert model.forward_pass_id==previous+1
   model.forward_pass_id=previous
  else:assert model.forward_pass_id==previous
  # Only now may we generate draft 3. The MTP graph captured the k=15
  # segment buffers; only the real k=3 runner verifies the resulting chain.
  on.seg.stage(2,3)
  on.cur['k']=3
  on.apply(w,3)
  d=w.draft_worker
  b.spec_info=on.eagle.build_eagle_verify_input(b,on.saved,d._topk1_parents_prealloc[:1],
   d._topk1_score_indices_prealloc[:1],on.seg.tokens[:,:3].contiguous(),None,target_worker=d.target_worker,
   topk=d.topk,num_steps=3,num_draft_tokens=4,tree_mask_mode=d.tree_mask_mode,device=d.device)
  preview(b.spec_info,4)
  answer=original(w,b,*a,**kw)
  assert on.cur['target_launch']==4
  return answer
 finally:
  on.saved=None
