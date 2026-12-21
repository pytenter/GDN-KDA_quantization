"""Private capture. Only committed target rows have durable hidden features."""
import os,hashlib
from pathlib import Path
from runner import dest,put,read,rows,ids
import torch
LAYERS=(4,8,12,16,22)
Q=os.environ['QHEAD']
STORE=Path(os.environ['QSTORE'])/dest.name
plan={}
for x in rows('fixed/panel.csv'):
 plan.setdefault(x['key'],{})[int(x['anchor'])]=x
class Capture:
 def __init__(self):
  self.key=None
  self.hooks=[]
 def install(self,model):
  if Q!='A':return
  assert len(model.model.layers)==24 and not self.hooks
  self.buffers={v:(torch.empty((n,5,1536),device='cuda',dtype=torch.bfloat16),torch.empty((n,),device='cuda',dtype=torch.long)) for v,n in [(True,16),(False,4096)]}
  self.marks=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
  def tap(j):
   def read_completed(module,a,kw,out):
    fb=kw['forward_batch']
    v=fb.forward_mode.is_target_verify()
    if not v and self.key is None:return
    h,r=out
    y=h if r is None else h+r
    assert y.dtype==torch.bfloat16 and y.shape[-1]==1536
    buf,pos=self.buffers[v];n=y.shape[0]
    assert 0<n<=len(pos) and kw['positions'].numel()==n
    if j==0:pos[:n].copy_(kw['positions'].reshape(-1))
    buf[:n,j].copy_(y)
    if not v:
     if j==0:self.pf=0
     assert self.pf==j
     self.pf+=1
     if j==4:self.prefill_n=n
   return read_completed
  for j,i in enumerate(LAYERS):
   self.hooks.append(model.model.layers[i].register_forward_hook(tap(j),with_kwargs=True))
  STORE.mkdir(mode=0o700,exist_ok=True,parents=True)
 def prepare(self,key):
  if Q!='A' or key not in plan:return
  if key!=self.key:
   if self.key is not None:assert self.closed
   self.key=key;self.limit=max(int(i['context']) for i in plan[key].values())
   self.offset=0;self.closed=False;self.sha=hashlib.sha256()
   self.stats=dict(key=key,layers=LAYERS,limit=self.limit,prefill_rows=0,verified_rows=0,prefill_calls=0,verify_calls=0,materialize_ms=0.,prefill_gpu_ms=0.)
   self.f=(STORE/(key+'.part')).open('xb')
  self.prefill_n=0
  self.marks[0].record()
 def append(self,key,verify,n=None):
  if Q!='A' or key not in plan or self.closed:return
  assert self.key==key
  if not verify:
   self.marks[1].record()
   n=self.prefill_n
   assert n and self.pf==5
  buf,pos=self.buffers[verify]
  use=min(int(n),self.limit-self.offset)
  if not verify:assert n==use
  assert 0<use<=len(buf) and pos[:use].tolist()==list(range(self.offset,self.offset+use)),(key,self.offset,verify,n,pos[:4].tolist())
  if not verify:self.stats['prefill_gpu_ms']+=self.marks[0].elapsed_time(self.marks[1])
  from time import perf_counter
  t=perf_counter()
  b=buf[:use].contiguous().view(torch.uint8).cpu().numpy().tobytes()
  self.sha.update(b);self.f.write(b)
  self.stats['materialize_ms']+=(perf_counter()-t)*1000
  self.offset+=use
  self.stats['verified_rows' if verify else 'prefill_rows']+=use
  self.stats['verify_calls' if verify else 'prefill_calls']+=1
  if self.offset==self.limit:
   self.f.flush();os.fsync(self.f.fileno());self.f.close()
   p=STORE/(key+'.bf16')
   assert not p.exists() and Path(self.f.name).stat().st_size==self.limit*15360
   os.replace(self.f.name,p)
   self.closed=True
   put(dest/(key+'.capture.json'),dict(self.stats,sha256=self.sha.hexdigest()))
capture=Capture()

def watch_load(cls):
 """Intercept only the draft weight iterator; compare unmodified loader inputs with all 403 expected tensors."""
 old=cls.load_weights
 def load(self,weights):
  expected=read('results/tensor_hashes.json')[Q];seen={}
  def tap():
   for name,w in weights:
    if name.startswith('model.layers.24.'):
     assert name not in seen and name in expected
     s,dt,sha=expected[name]
     assert list(w.shape)==s and str(w.dtype)=={'BF16':'torch.bfloat16','F32':'torch.float32'}[dt]
     actual=hashlib.sha256(w.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()
     assert actual==sha,name
     seen[name]=actual
    yield name,w
  oldbase=self.base_load_weights_func;translated=[]
  def mapping(*a,**kw):
   result=oldbase(*a,**kw)
   translated.extend(sorted(result))
   return result
  self.base_load_weights_func=mapping
  try:ret=old(self,tap())
  finally:self.base_load_weights_func=oldbase
  put(dest/'sidecar.json',dict(q=Q,raw=seen,translated=translated,expected=len(expected),not_seen=sorted(set(expected)-set(seen))))
  assert seen.keys()==expected.keys() and len(seen)==403 and translated,(len(seen),len(translated))
  return ret
 cls.load_weights=load
