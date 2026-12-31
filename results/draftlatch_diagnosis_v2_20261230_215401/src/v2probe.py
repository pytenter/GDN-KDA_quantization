"""Events only in pass zero. Keep CPU endpoints in us from start of calibrated trace."""
import os,json,time
from pathlib import Path
from functools import wraps
now=time.perf_counter_ns
class Events:
 def __init__(self,t):
  self.t=t;self.pool=[];self.origin=None;self.streams={};self.stack=[]
 def calibration(self):
  es=[]
  for i in range(20):
   ev=self.t.cuda.Event(enable_timing=True);ev.record();ev.synchronize()
   a=now();ev.record();ev.synchronize();b=now()
   es.append((b-a,(a+b)//2,ev))
  return min(es,key=lambda v:v[0])
 def begin(self,z):
  if self.origin is None:
   if not self.pool:
    self.pool=[self.t.cuda.Event(enable_timing=True) for _ in range(125000)]
    for ev in self.pool:ev.record()
   self.t.cuda.synchronize()
   self.n=0;self.origin=self.calibration()
  z['ticks']=[];z['reads']=[]
  self.mark(z,'forward+')
 def mark(self,z,label):
  ev=self.pool[self.n];self.n+=1;s=self.t.cuda.current_stream()
  sid=self.streams.setdefault(s.cuda_stream,len(self.streams))
  a=now();ev.record(s);b=now()
  z['ticks'].append((label,a,b,ev,sid))
 def wrap(self,z,label,fn):
  self.mark(z,label+'+');self.stack.append(label)
  try:return fn()
  finally:self.stack.pop();self.mark(z,label+'-')
 def finish(self,zs):
  if self.origin is None:return
  self.t.cuda.synchronize();ra,a,ea=self.origin;rb,b,eb=self.calibration()
  ms=ea.elapsed_time(eb);assert ms>0
  for z in zs:
   if 'ticks' not in z:continue
   z['cal']=[ra/1000,rb/1000,(b-a)/ms/1e6]
   z['times']=[[k,(x-a)/1000,(y-a)/1000,ea.elapsed_time(e)*(b-a)/ms/1000,i]for k,x,y,e,i in z.pop('ticks')]
   z['reads']=[[(l-a)/1000,(h-a)/1000]for l,h in z['reads']]
   if 'proc' in z:z['proc']=[(v-a)/1000 for v in z['proc']]
   if 'extra_snapshot' in z:
    ii,hh,o=z.pop('extra_snapshot');k=z['k']
    chain=z['dl_chain'].view(-1)
    assert int(ii)==int(chain[k]),'entropy not using last candidate'
    q=float(hh);v=int(o);want=k if q>z.pop('svip_bound') else (-1 if k<14 else 15)
    assert v==want,(q,v,want)
    if 'extra_read'in z:assert v==z['extra_read']
    z['extra_checked']=True
  self.origin=None
def install_ar():
 from sglang.srt.managers.scheduler import Scheduler
 from sglang.srt.model_executor.model_runner import ModelRunner
 from sglang.srt.model_executor.runner_backend.full_cuda_graph_backend import FullCudaGraphBackend
 import torch
 R=Events(torch);cur=[None];proc=[None];batches={}
 def wrap(cls,name,tag):
  orig=getattr(cls,name)
  @wraps(orig)
  def fn(*aa,**kw):
   if cur[0] is None:return orig(*aa,**kw)
   return R.wrap(cur[0],tag,lambda:orig(*aa,**kw))
  setattr(cls,name,fn)
 wrap(FullCudaGraphBackend,'replay','ar_graph')
 wrap(ModelRunner,'sample','sample')
 oldrun=Scheduler.run_batch
 @wraps(oldrun)
 def run(self,batch,*a,**kw):
  rid=batch.reqs[0].rid if len(batch.reqs)==1 else ''
  if rid.startswith('early:') and rid.endswith(':ar:0') and 'warm-' not in rid and batch.forward_mode.is_decode():
   z={};R.begin(z);cur[0]=z
   try:
    y=oldrun(self,batch,*a,**kw)
    R.mark(z,'forward-');z['graph']=int(y.can_run_cuda_graph)
    batches.setdefault(rid,[]).append(z)
    y.v2row=z
    return y
   finally:cur[0]=None
  return oldrun(self,batch,*a,**kw)
 Scheduler.run_batch=run
 oldproc=Scheduler.process_batch_result
 @wraps(oldproc)
 def process(self,batch,result,*a,**kw):
  z=getattr(result,'v2row',None)
  if z is None:return oldproc(self,batch,result,*a,**kw)
  t=now();proc[0]=z
  try:return oldproc(self,batch,result,*a,**kw)
  finally:proc[0]=None;z['proc']=[t,now()]
 Scheduler.process_batch_result=process
 oldsync=torch.cuda.Event.synchronize
 @wraps(oldsync)
 def wait(e,*a,**kw):
  if proc[0] is None:return oldsync(e,*a,**kw)
  t=now()
  try:return oldsync(e,*a,**kw)
  finally:proc[0]['reads'].append((t,now()))
 torch.cuda.Event.synchronize=wait
 oldstatus=Scheduler.get_internal_state
 @wraps(oldstatus)
 def status(self,*a,**kw):
  res=oldstatus(self,*a,**kw)
  for rid,zs in batches.items():
   R.finish(zs)
   dest=Path(os.environ["EARLY_ONLINE_OUT"])/'ar_trace';dest.mkdir(exist_ok=True)
   (dest/(rid+'.json')).write_text(json.dumps(zs))
  batches.clear()
  return res
 Scheduler.get_internal_state=status
