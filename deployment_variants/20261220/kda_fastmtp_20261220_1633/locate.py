"""Disentangle single vs double rounding and the effective service rotary table from nominal config."""
import torch,os,sys,verified
from runner import put
from ling_head import load_ling
from collection import diff
from pathlib import Path
import torch.nn.functional as F
torch.set_float32_matmul_precision('highest')
m=load_ling(os.environ['P2_TARGET'],os.environ['BASE'],'cuda','frozen')
rows=[]
with torch.no_grad():
 for i in range(3):
  p=Path(sys.argv[1])
  b=torch.load(p/f'short{i}.pt',weights_only=True,map_location='cuda')
  assert torch.equal(b['pos'],b['positions_at_write'])
  row={}
  for label,x in [('enorm',F.embedding(b['ids'],m.embedding)),('hnorm',b['h'])]:
   v=x.float()
   z=v*torch.rsqrt(v.square().mean(-1,keepdim=True)+m.c.eps)
   w=m.get(label+'.weight')
   ref=b[label]
   single=(w.float()*z).to(w.dtype)
   old=m.norm(x,label)
   assert torch.equal(old,z.to(w.dtype)*w)
   row[label]=dict(double=diff(old,ref),single=diff(single,ref))
  tab=b['cache']
  row['rope']={}
  pos=torch.arange(len(tab),device=tab.device)[:,None].float()
  for theta in (600000.,6000000.):
   angle=pos/(theta**(torch.arange(0,64,2,device=pos.device).float()[None,:]/64))
   row['rope'][str(theta)]=diff(torch.cat((angle.cos(),angle.sin()),1).to(tab.dtype),tab)
  print(row,flush=True);rows.append(row)
put('results/locate.json',rows)
