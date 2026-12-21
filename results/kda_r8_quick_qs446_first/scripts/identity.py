"""Check D and S1a100 decisions and realized paths in the private workspace; export counts only."""
import os, csv, sys, json
from pathlib import Path
from collections import Counter
base=Path(os.environ['BASE'])
if __name__=='__main__':
 assert __debug__
 p=Path(os.environ['E4'])
 sys.path.insert(0,str(p))
 from lib4 import read, rows, sealed
 jobs=rows(p/'jobs.csv')
 phase=read(p/'protocol.json')['phase']
 assert p==base.with_name(base.name+'_'+phase) and phase in ('screen','confirm')
 counter=Counter()
 for j in jobs:
  if j['method']!='D':continue
  def get(name):
   unit='-'.join([j['key'],name,j['rep']])
   assert sealed(j['stage'],unit)
   ref=read(p/j['stage']/'receipts'/(unit+'.json'))
   d=read(p/ref['doc'])
   return d['input_sha'],d['output_sha'],[(x['before'],x['k'],x['L'],x['N'],x['actions']) for x in d['trace']['rounds']]
  u,v=get('D'),get('S1a100')
  assert u[:2]==v[:2]
  a,b=u[2],v[2]
  counter.update(dict(pairs=1,matched_actions=int(a==b),matched_paths=int([z[:4] for z in a]==[z[:4] for z in b]),D_rounds=len(a),S1_rounds=len(b),D_multiple_reads=sum(len(z[4])>1 for z in a)))
 assert counter['pairs']==(8 if phase=='screen' else 16)
 path=base/'sanitized'/'identity.json'
 old=read(path) if path.exists() else {}
 old[phase]=dict(counter)
 path.write_text(json.dumps(old,indent=2))
 print(phase,dict(counter))
