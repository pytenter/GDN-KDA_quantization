"""Shared causal stopping interface. Depth never includes the target bonus."""
import numpy as np
METHODS={'A':'AR','B':'Fixed-2','C':'Ours-11-K15','D':'Ours-01-K15','E':'Ours-11-K4','F':'Ours-01-K4'}
def limits(code):
 assert code in ('C','D','E','F')
 return (15 if code in 'CD' else 4),int(code in 'CE')
def stop(m,best,cap,extra):
 assert 1<=m<=best<=cap
 if m==cap:return m
 if best==m:return m+(extra if m==1 else 1)
 return best if best==m+1 else -1
def select(probs,charge,code):
 cap,extra=limits(code)
 for m in range(1,cap):
  score=1+probs[m-1].cumsum()[m-1:cap]-charge[m-1:cap]
  a=stop(m,m+int(score.argmax()),cap,extra)
  if a>0:return a,m
 raise AssertionError
def test():
 import torch
 from actions import act
 n=0
 for cap in (4,15):
  for flag in (0,1):
   for m in range(1,cap+1):
    z=torch.arange(m,cap+1)
    ref=act(m,z,(flag,1)).tolist() if m<cap else [cap]
    assert [stop(m,j,cap,flag) for j in range(m,cap+1)]==ref
    n+=len(z)
 return n
