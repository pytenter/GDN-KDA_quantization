"""Balanced natural generation. Persistent task keys include block/rep or AA session/label."""
from pathlib import Path
from runner import dest,read,put,mode,h,ids
import os,subprocess,time
import ledger as a
def health():
 r=subprocess.check_output(['nvidia-smi','-i',os.environ['P2_GPU_UUID'],'--query-gpu=temperature.gpu,clocks.sm,clocks.mem,power.draw,memory.used','--format=csv,noheader,nounits'],text=True).strip()
 return [float(v) if v.strip() not in ('N/A','[N/A]') else -1 for v in r.split(',')]
def tasks():
 if a.smoke:return []
 g='aa' if a.aa else 'natural'
 jobs=[x for x in a.plan(g) if x['session' if a.aa else 'wave']==a.job.split('_')[1]]
 assert len(jobs)==len({x['task_id'] for x in jobs})==128
 return jobs
def execute(run,meta,order):
 from execution import verify
 from joint_check import check as cpu_check
 table={r['key']:r for r in meta}
 bank=read('frozen/short.json')
 assert mode=='closed' and (a.wave or a.aa or a.smoke)
 jobs=tasks();g='aa' if a.aa else 'natural'
 methods=['P2','DF0','OF1'] if a.aa else ['P2','OF1']+[a.block()+'_'+j for j in 'C0 H1 H2 H3 H4 H5'.split()]
 assert a.smoke or set(methods)=={t['method'] for t in jobs}
 put(dest/'plan.json',dict(jobs=jobs,signature=a.sig(g)))
 def check(doc,key,m,cap):
  verify(doc,key,'Q')
  assert doc['cap']==cap and doc['rid'].split(':')[-1].split('-')[0]==m
  for t in doc['trace']['rounds']:
   assert t['draft']==t['extend']==1 and t['target_launch']==t['w']==t['k']+1
   cpu_check(bank,table,key,m,t['k'],t['actions'],t['obs'],t['values'],t.get('decision_at'))
 def trial(k,m,tag,cap):
  doc=run(k,'Q',m+'-'+tag,cap)
  check(doc,k,m,cap)
  return doc
 for j,key in enumerate(['he-speed32-02','v3-speed32-096']):
  for m in (methods if j==0 else reversed(methods)):trial(key,m,'warm'+str(j),48)
 put(dest/'warm.json',dict(ok=True,methods=methods))
 for z in jobs:
  key,m,name=z['key'],z['method'],z['task_id']
  if a.sealed(g,name,True):
   q=a.load(g,name);assert q['task']==z;check(q,key,m,4096);continue
  if (Path('ops/isolate')/m).exists():continue
  put(dest/'active.json',z)
  pre=health();start=time.time()
  x=trial(key,m,name,4096)
  x.update(start=start,pre=pre,post=health(),method=m,task=z,key=key)
  a.seal(g,name,x)
  print('REQUEST',name,x['n'],round(x['decode_n']*1e9/x['decode_ns'],2),flush=True)
 assert all(a.sealed(g,t['task_id']) or (Path('ops/isolate')/t['method']).exists() for t in jobs)
 put(dest/'pass.json',dict(ok=True,n=sum(a.sealed(g,t['task_id']) for t in jobs)))
