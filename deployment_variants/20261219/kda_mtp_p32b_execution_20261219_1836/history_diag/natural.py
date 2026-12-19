"""Separate, untimed numerical audit of EF2 on its own trajectory."""
from pathlib import Path
from runner import read,dest,put,h
from execution import verify
import math
def execute(run,meta,order):
 bank=read('frozen/short.json')
 a=run(order[0],'Q','OF2-recheckWarm',48);verify(a,order[0],'Q')
 put(dest/'warm.json',dict(ok=True))
 for m in meta:
  if m['group']!='speed32':continue
  key=m['key']
  path=dest/(key+'.diag')
  doc=run(key,'Q','OF2-recheck',4096);verify(doc,key,'Q')
  x=doc['trace']['rounds']
  for j in (1,2):
   orig=read('raw/closed-'+key+'-OF2-'+str(j)+'.json')
   seq=orig['trace']['rounds'];assert len(seq)==len(x)
   for a,b in zip(x,seq):
    assert all(a[z]==b[z] for z in ('before','k','L','N','actions','target_launch','fold','decision_at'))
  put(path,dict(key=key,output_sha=doc['output_sha'],verified=2,fields='before k L N prob p1 p2 prev mean2 mean4 mean8 pass1 pass2 delta n observed2 streak8'.split(),data=[[r['before'],r['k'],r['L'],r['N'],*r['audit_numeric']] for r in x]))
  print('SEALED','diag',key,len(x),sum(r['k']==3 for r in x),flush=True)
 assert len(list(dest.glob('*.diag')))==16
 put(dest/'pass.json',dict(ok=True,n=16))
