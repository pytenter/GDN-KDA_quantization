"""Private capture. Only committed target rows have durable hidden features."""
import os,hashlib
from pathlib import Path
from runner import dest,put,read,rows,ids
import torch
Q=os.environ['QHEAD']
plan={}
for x in rows('fixed/panel.csv'):
 plan.setdefault(x['key'],{})[int(x['anchor'])]=x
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
