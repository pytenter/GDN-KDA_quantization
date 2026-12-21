"""No GPU. Test boundaries, graph-shaped classification and policy math."""
from pathlib import Path
import ast,random,sys
for f in [*Path('src').glob('*.py'),*Path('.').glob('*.py')]:ast.parse(f.read_text())
sys.path.insert(0,'src')
from extheads import Head,Predictor,dv_step,update
from policy import test,stop
from calibrate import GRID
import torch
class Graph:
 def __init__(self,f):self.f=f
 def replay(self):self.f()
torch.manual_seed(446)
assert test()==260 and len(GRID)==23
checks=0
for d in [0,3]:
 x=torch.randn(1,17).bfloat16()
 m=Head(d,17).eval().requires_grad_(False)
 assert len(list(m.parameters()))==2+(2 if d else 0)
 for v in [.1,.3,.5,.7,.9]:
  p=Predictor(m,v,x,Graph)
  for j in range(4):
   p.acc.fill_(1.)
   a=1.
   for i in range(14):
    x.normal_();p.graph.replay()
    a*=float(m(x).softmax(-1)[0,1]);assert abs(p.acc.item()-a)<1e-6
    assert bool(p.stop)==(1-a>v);checks+=1
for a in [.7,.8,.85,.9]:
 st=(.6,None)
 for i in range(400):
  k=i%15+1;L=(i//3)%(k+1)
  old,r=st
  st=update(st,L,k,a)
  assert st[1]==(L/k if r is None else .5*(L/k+r))
  assert abs(st[0]-old-(.001 if st[1]<=a else -.001))<1e-13
  assert dv_step(st[0],st[0],1)==-1 and dv_step(st[0]-1e-8,st[0],1)==1
  checks+=1
print('CPU PASS',checks,'+ 260 cost/stop cases')
