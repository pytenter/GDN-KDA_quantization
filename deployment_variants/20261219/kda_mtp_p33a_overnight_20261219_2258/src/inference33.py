"""Causal prediction, one captured computation per head layout. No references or labels."""
import torch, numpy as np
from pathlib import Path
import ledger
from runner import put,dest,read
from hidden33 import use_t
from p1_kernel import current
def fields(m):return dict(C0='C',H1='T',H2='M',H3='CT',H4='CM',H5='CTM')[m.split('_')[-1]]
def packed(m):return ['s2','r3'] if m[1]=='C' else ['s3']
def packet(m,fold):return Path('frozen/heads')/(m+'-'+str(fold)+'.npz')
def design(m,C,T,M):return [v for t,v in zip('CTM',(C,T,M)) if t in fields(m)]
def init(on):
 block=ledger.block();on.hp={};on.cpu_params={}
 if not block:return
 for suffix in 'C0 H1 H2 H3 H4 H5'.split():
  m=block+'_'+suffix;d=sum(5 if t=='C' else 1536 for t in fields(m))
  alloc=on.seg.values.new_zeros
  params={}
  for h in packed(m):
   shape={'mu':(d,),'sd':(d,),'w':(d,) if m[0]=='L' else (32,d),'b':(1,) if m[0]=='L' else (32,)}
   if m[0]=='M':shape.update(v=(32,),c=(1,))
   for k,s in shape.items():
    params[h+k]=alloc(s)
    if k=='sd':params[h+k].fill_(1)
  params['threshold']=alloc(1)
  on.hp[m]=params
  on.sgraph[m]=on.seg._graph(lambda:score(on,m))
 put(dest/'prediction_graphs.json',{m:{k:list(t.shape) for k,t in a.items()} for m,a in on.hp.items()})
def bind(on,key):
 fold=on.meta[key]['fold']
 for m,v in on.hp.items():
  fn=packet(m,fold)
  with np.load(fn,allow_pickle=False) as n:
   assert str(n['fold'])==fold and key in n['test'] and key not in n['train']
   assert float(n['threshold'][0])==float(np.float32(on.bank[fold]['cost']['32K']['q3']))
   on.cpu_params[m]={k:torch.from_numpy(n[k].copy()) for k in v}
   for name,t in v.items():
    a=on.cpu_params[m][name];assert t.shape==a.shape and a.dtype==torch.float32
    t.copy_(a)
def pred(m,x,p):
 def run(t):
  z=(x-p[t+'mu'])/p[t+'sd']
  if m[0]=='L':a=z.dot(p[t+'w'])+p[t+'b']
  else:a=torch.addmv(p[t+'b'],p[t+'w'],z).relu().dot(p[t+'v'])+p[t+'c']
  return a.sigmoid()
 return run('s2')*run('r3') if m[1]=='C' else run('s3')
def score(on,m):
 s=on.seg;p=on.hp[m]
 x=[]
 if 'C' in fields(m):
  current(s,0);current(s,1)
  v=s.values[0,:2,0]
  x+=[v[1:],v[:1],v.log().sum().view(1),v.min().view(1),(v[:1]+v[1:])*.5]
 if 'T' in fields(m):x.append(on.tbuf.float())
 if 'M' in fields(m):x.append(s.carry[0].float())
 q=pred(m,torch.cat(x) if len(x)>1 else x[0],p)
 s.values[0,1,5:6].copy_(q)
 on.answer.copy_((q[0]>p['threshold'][0]).long())
def cpu_audit(on,m,t,row):
 # Independent of stage(2,3), which may have overwritten carry.
 tt,mm,pp=on.before_feature
 assert torch.equal(t,tt)
 a,b=pp.cpu()
 c=torch.stack([b,a,a.log()+b.log(),torch.minimum(a,b),(a+b)*.5])
 x=torch.cat(design(m,c,tt.float().cpu(),mm.float().cpu()))
 z=on.cpu_params[m]
 value=pred(m,x,z).item()
 diff=abs(value-row['values'][0])
 assert diff<5e-5 and row['k']==2+int(value>z['threshold'].item()),(m,value,row['values'],diff)
 return diff
