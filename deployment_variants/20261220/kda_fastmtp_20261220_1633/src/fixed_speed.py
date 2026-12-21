"""Conditional extension, enabled only after checking the native R4 panel."""
import os,random
from pathlib import Path
from runner import ids,h,read,put,rows,dest
def go(run,inputs,meta,order,args):
 q=os.environ['QHEAD']; rep=int(os.environ['REP'])
 assert rep in (1,2,3)
 assert read('results/go_speed.json')['proceed'] and q in read('results/go_speed.json')['arms']
 assert read(dest/'sidecar.json')['q']==q
 out=Path('raw')/'speed'/q/str(rep)
 out.mkdir(exist_ok=True,parents=True)
 keys=sorted(inputs)
 random.Random(448+rep).shuffle(keys)
 assert len(keys)==32
 for j,k in enumerate([1,2,3,4,5]):
  run(max(inputs,key=lambda x:len(inputs[x])),k,'warm',48)
 done={}
 for i,key in enumerate(keys):
  y=read(Path('raw/AR')/(key+'.json'))
  u=[1,2,3,4,5];j=(i+2*rep)%5
  for k in (u[j:]+u[:j])[::(-1 if rep==2 else 1)]:
   p=out/f'{key}-{k}.json'
   if p.with_suffix('.sha').exists():
    assert h(p.read_bytes())==read(p.with_suffix('.sha'));d=read(p)
   else:
    d=run(key,k,'speed',4096)
    d.update(arm=q,rep=rep,attempt=dest.name,k=k,key=key)
   assert d['input_sha']==y['input_sha']==ids(inputs[key]) and d['ids']==y['ids'] and d['finish']==y['finish']
   assert d['n']==len(d['ids']) and d['output_sha']==ids(d['ids'])
   v=d['trace']['rounds'];assert sum(r['N'] for r in v)==len(d['ids'])-1
   assert all(r['fold']==1 and r['rows']==r['w']==k+1 and r['ext_split']==16 and r['k']==k for r in v)
   assert d['first_n']>0 and d['decode_n']==d['n']-d['first_n']
   if not p.with_suffix('.sha').exists():put(p,d);put(p.with_suffix('.sha'),h(p.read_bytes()))
   done[p.stem]=read(p.with_suffix('.sha'))
   print('SPEED_SEAL',q,rep,len(done),flush=True)
 assert len(done)==160
 put(out/'complete.json',done)
