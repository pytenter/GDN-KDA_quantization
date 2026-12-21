"""Exercise the real supervisor loop and lock without scheduling any model work."""
from pathlib import Path
import tempfile,os,sys,subprocess,contextlib,io,json
from runner import put,read,rows
import supervise as s, ledger as a
from joint_check import check
def test():
 os.environ['FAKE33']='1'
 plans={g:a.plan(g) for g in ('replay','natural','aa','capture')}
 assert [len(v) for v in plans.values()]==[13392,1024,256,16]
 for g,q in plans.items():assert len({x['task_id'] for x in q})==len(q)
 import train33
 import torch,numpy as np
 from inference33 import pred
 for code in 'LC LD MC MD'.split():
  x=torch.randn((120,17),generator=torch.Generator().manual_seed(1))
  y=(x[:,0]>.2).float()
  w={};z=1
  for hd in train33.packed(code):
   v,steps,l=train33.fit(x,y,code[0],1)
   w.update({hd+k:t for k,t in v.items()})
   z=z*train33.measure(v,x)
  assert np.max(abs(z-np.array([pred(code,t,w).item() for t in x])))<1e-5
 bank={'0':{'cost':{'32K':{'q3':.5}}}}
 check(bank,{'k':{'fold':'0'}},'k','LC_H4',2,[[2,0,2]],[.6,.2],[.5],'O')
 orig=Path.cwd()
 with tempfile.TemporaryDirectory() as td:
  os.chdir(td);Path('ops/ok').mkdir(parents=True)
  guard=s.lock()
  try:s.lock()
  except BlockingIOError:pass
  else:raise AssertionError('double acquisition')
  seen=[]
  def task(k,tag):
   seen.append(k)
   if k=='interrupted' and seen.count(k)==1:raise KeyboardInterrupt
   if k=='bad':raise RuntimeError('isolated')
  def report(k):put('report.json',dict(last=k))
  stages=['first','interrupted','bad','last']
  try:s.loop(stages,task,report)
  except KeyboardInterrupt:pass
  with contextlib.redirect_stderr(io.StringIO()):s.loop(stages,task,report)
  assert seen==['first','interrupted','interrupted','bad','bad','bad','last'] and read('report.json')['last']=='last' and not Path('ops/ok/bad').exists()
  guard.close();os.chdir(orig)
 print('PASS CPU: 4 heads, equality, manifest, abort and resume, continued after 3 simulated failures, exclusion, automatic report')
if __name__=='__main__':test()
