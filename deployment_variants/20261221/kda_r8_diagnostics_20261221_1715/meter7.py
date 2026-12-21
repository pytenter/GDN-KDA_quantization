"""Dedicated replica. The original application and profiling runs never share a graph or stream."""
from time import perf_counter_ns as now
import torch
from reference import decode
from runner import dest,put
def capture(on):
 from device43 import decision
 on.observer=None;on.eventgraph={}
 for t in range(1,15):
  for b in (1,2):
   if t<=b:continue
   ev=[torch.cuda.Event(enable_timing=True,external=True) for _ in range(2)]
   def inject():
    ev[0].record();decision(on,t,b);ev[1].record()
   on.eventgraph[t,b]=(on.seg._graph(inject),ev)
def mark(on,i):
 u=on.observer
 if u is not None:
  assert u['stream']==torch.cuda.current_stream().cuda_stream
  u['stamp'][i]=now()
  u['ev'][i].record()
def setup(on,t):
 on.observer=None
 if t is not None:
  m,b,k,side=t
  on.observer=dict(m=m,b=b,k=k,side=side,stream=torch.cuda.current_stream().cuda_stream,stamp={},ev=[torch.cuda.Event(enable_timing=True) for _ in range(9)],wait=0)
  for e in on.observer['ev']:e.record()
def live(on):
 from device43 import readback
 u=on.observer
 s=on.seg;acts=on.cur['actions'];m=u['m'];b=u['b'];k=u['k']
 for t in range(1,m+1):
  if t>1:s.stage(t-1,t)
  acts.append(decode(readback(on,(t,1)),t))
 mark(on,0)
 for t in range(m,m+b):s.stage(t,t+1)
 mark(on,1)
 if u['side']:
  graph,ev=on.eventgraph[m+b,b]
  graph.replay()
  mark(on,2)
  on.host.copy_(on.word,non_blocking=True)
  mark(on,3);on.fence.record()
  tick=now();on.fence.synchronize();u['wait']=now()-tick
  word=int(on.view[()]);acts.append(decode(word,m+b))
 else:
  mark(on,2);mark(on,3)
 mark(on,4)
 for t in range(m+b,k):s.stage(t,t+1)
 mark(on,5)
 return k
def finish(on,v):
 u=on.observer
 if u is None:return
 mark(on,8)
def read(on):
 u=on.observer
 if u is None:return None
 assert set(u['stamp'])==set(range(9))
 gpu=lambda i,j:1e3*u['ev'][i].elapsed_time(u['ev'][j])
 cpu=lambda i,j:(u['stamp'][j]-u['stamp'][i])*1e-3
 m,b=u['m'],u['b']
 g0,g1=on.eventgraph[m+b,b][1]
 stats=dict(gpu_judge_us=1e3*g0.elapsed_time(g1) if u['side'] else 0.,
  cpu_wait_us=u['wait']*1e-3,cpu_submit_extra_us=cpu(1,4)-u['wait']*.001,cpu_common_draft_submit_us=cpu(0,1),
  cpu_post_to_verify_us=cpu(4,6),gpu_draft_span_us=gpu(0,1),gpu_extra_span_us=gpu(1,2),gpu_copy_span_us=gpu(2,3),gpu_hostgap_us=gpu(3,4),
  gpu_suffix_us=gpu(4,5),gpu_gap_before_target_us=gpu(5,6),gpu_target_graph_us=gpu(6,7),gpu_through_post_us=gpu(7,8),gpu_total_span_us=gpu(0,8))
 on.observer=None
 return stats

