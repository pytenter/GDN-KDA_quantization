"""Separate instrumented replays. CPU times are not added to device interval durations."""
import torch
from time import perf_counter_ns as ns

class Line:
 def __init__(self):
  self.pool=[torch.cuda.Event(enable_timing=True) for _ in range(55)]
  self.stream=torch.cuda.current_stream()
  for e in self.pool:e.record()
  self.ev={};self.cpu={}
 def mark(self,name):
  assert name not in self.ev
  t=ns()
  ev=self.pool[len(self.ev)]
  ev.record()
  self.ev[name]=ev;self.cpu[name]=t
 def pinned(self,name):self.cpu[name]=ns()
 def result(self,extra):
  origin=self.ev['start'];ts=self.cpu['start']
  gpu={k:1000*origin.elapsed_time(e) for k,e in self.ev.items()}
  if extra:
   gpu.update({k:1000*origin.elapsed_time(e) for k,e in zip(['feature','head','scored'],extra)})
  return dict(host_us={k:(t-ts)/1000 for k,t in self.cpu.items()},stream_us=gpu)

def install(c,states):
 # Bind only target graph replays, upstream runner's backend can be shared.
 from sglang.srt.speculative import eagle_worker_common as cm
 seen=set()
 def hook(obj,name,pair):
  orig=getattr(obj,name)
  def timed(*a,**kw):
   tr=c.get('line')
   if not tr or (name=='replay' and not c.get('targeting')):return orig(*a,**kw)
   tr.mark(pair[0]);out=orig(*a,**kw);tr.mark(pair[1])
   return out
  setattr(obj,name,timed)
 for st in states.values():
  owner=st.target_graph_runner.backend
  if id(owner) not in seen:
   hook(owner,'replay',('launch','replayed'));seen.add(id(owner))
 hook(cm,'eagle_prepare_for_verify',('prepare','ready'))
 hook(cm,'eagle_sample',('accept','sampled'))
 hook(cm,'commit_mamba_states_after_verify',('commit','committed'))
