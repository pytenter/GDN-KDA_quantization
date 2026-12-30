"""CPU submit endpoints + CUDA stream events. Only arm in rep 0."""
from time import perf_counter_ns as now

class Recorder:
 def __init__(self,torch):
  self.t=torch;self.pool=[];self.clock=None;self.streams={};self.stack=[]
 def calibrate(self):
  samples=[]
  for _ in range(20):
   e=self.t.cuda.Event(enable_timing=True)
   e.record();e.synchronize()
   a=now();e.record();e.synchronize();b=now()
   samples.append((b-a,(a+b)//2,e))
  return min(samples,key=lambda x:x[0])
 def start(self,z):
  if self.clock is None:
   if not self.pool:
    self.pool=[self.t.cuda.Event(enable_timing=True) for i in range(12000)]
    for e in self.pool:e.record()
   self.t.cuda.synchronize()
   self.i=0; self.clock=self.calibrate()
  z['marks']=[];z['reads']=[]
  self.tag(z,'forward+')
 def tag(self,z,label):
  e=self.pool[self.i]; self.i+=1
  s=self.t.cuda.current_stream()
  key=self.streams.setdefault(s.cuda_stream,len(self.streams))
  a=now();e.record(s);b=now()
  z['marks'].append((label,a,b,e,key))
 def call(self,z,label,fn):
  self.tag(z,label+'+')
  self.stack.append(label)
  try:return fn()
  finally:
   self.stack.pop()
   self.tag(z,label+'-')
 def finish(self,records):
  if self.clock is None:return
  self.t.cuda.synchronize()
  da,a,ea=self.clock; db,b,eb=self.calibrate()
  dur=ea.elapsed_time(eb)
  assert dur>0
  for batches in records.values():
   for z in batches:
    if 'marks' not in z:continue
    off=z['marks'][0][1]
    z['times']=[[lab,(x-off)/1000,(y-off)/1000,((a-off)+ea.elapsed_time(ev)*(b-a)/dur)/1000,s] for lab,x,y,ev,s in z.pop('marks')]
    z['reads']=[[(x-off)/1000,(y-off)/1000] for x,y in z['reads']]
    z['cal']=[da/1e3,db/1e3,(b-a)/(dur*1e6)]
  self.clock=None
