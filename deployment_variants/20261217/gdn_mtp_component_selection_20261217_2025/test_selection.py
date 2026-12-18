from plan_selection import *
from paper import update,Head,dv_step
from actions import act,switch
import torch,math,numpy as np,random,collections
torch.set_num_threads(1)
checks=0
assert dv_step(.6,.6,1)==-1 and dv_step(.5999,.6,1)==1 and dv_step(.6,.6,14)==15
assert update((.6,None),7,10,.7)==(.601,.7)
assert update((.6,None),15,15,.7)==(.599,1.)
for d in (0,3):
 h=Head(d);assert sum(a.numel()for a in h.parameters())==8194+(4096**2+4096)*(d>0)
 if d:
  x=torch.randn(2,4096);z=x
  for _ in range(3):z=z+torch.nn.functional.silu(h.res(z))
  assert torch.equal(h(x),h.out(z))
 del h
for m in range(1,16):
 for best in range(m,16):
  for a in internal[:8]:
   flags=switch(a)
   assert chooser(m,best,*flags)==int(act(m,torch.tensor(best),flags))
   checks+=1
for g in bands:
 cfg=config()
 for m in range(1,15):
  for base in ['lean','linear']:
   assert all(cfg['live'][g][base+suffix]==cfg['live'][g][base]for suffix in ['10','01','11'])
 for q in read(B/'tasks.json').values():
  if q['phase']=='hi' and q['band']==g:
   assert all(len(v)==len(set(v))==19 for v in q['order'].values())
print('ok',checks)
