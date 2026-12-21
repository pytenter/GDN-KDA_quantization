"""One single-head benchmark block or a separate instrumented preflight."""
import os,sys
from pathlib import Path
from runner import read,put,rows,dest,ids
def go(run,inputs,meta,order,args):
 q=os.environ['QHEAD']
 assert read(dest/'sidecar.json')['q']==q
 assert len(inputs)==32
 if os.environ['P2_MODE']=='timing-probe':
  # Only public lengths and IDs for probe scheduling. No reference output used by engine.
  public=[r for r in rows('fixed/natural.csv') if r['arm']=='A1' and r['repeat']=='1']
  for k in range(1,6):
   run(max(inputs,key=lambda x:len(inputs[x])),k,'warm',48)
   for b in ('8K','32K'):
    item=next(r for r in public if r['cell'].startswith(b+'-') and int(r['n'])>256)
    doc=run(item['key'],k,'events',192)
    assert doc['n']==192 and doc['trace']['rounds'][0]['gpu']['target']['ms']>0
    assert doc['ids']==read(Path('raw/AR')/(item['key']+'.json'))['ids'][:192]
  return
 jobs=rows(os.environ['AB_JOBS'])
 assert len(jobs)==32 and {r['key'] for r in jobs}==set(inputs)
 assert all(r['tag']==q and r['k']==jobs[0]['k'] for r in jobs)
 k=int(jobs[0]['k'])
 run(max(inputs,key=lambda x:len(inputs[x])),k,'warm',48)
 for i,r in enumerate(jobs):
  key=r['key']
  d=run(key,k,'speed',4096)
  # Compare only after generation.
  y=read(Path('raw/AR')/(key+'.json'))
  if d['ids']!=y['ids'] or d['finish']!=y['finish']:
   pos=next((j for j,(a,b) in enumerate(zip(d['ids'],y['ids'])) if a!=b),min(d['n'],len(y['ids'])))
   put(dest/'mismatch.json',dict(key=key,tag=q,k=k,first_index=pos,observed=d['ids'][pos:pos+1],reference=y['ids'][pos:pos+1],end=d['finish'],expected=y['finish']))
   raise ValueError(('A1 divergence',q,key,k,pos))
  v=d['trace']['rounds']
  assert d['input_sha']==ids(inputs[key]) and d['output_sha']==ids(d['ids'])
  assert sum(t['N'] for t in v)==d['decode_n']==len(d['ids'])-1 and d['first_n']==1
  assert all(t['fold']==1 and t['rows']==t['w']==k+1 and t['ext_split']==16 and t['k']==k and 'gpu' not in t for t in v)
  print('BLOCK_REQUEST',q,k,i+1,flush=True)
