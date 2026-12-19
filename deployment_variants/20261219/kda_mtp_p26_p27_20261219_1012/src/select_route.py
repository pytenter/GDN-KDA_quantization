"""One predeclared decision. Only fold zero can influence the frozen route."""
from pathlib import Path
import statistics as st,math,hashlib
from runner import read,put,h
S=[0,8,16,32]
def ratio(rows,s,phase):
 def val(r):return r['wall_ns'] if phase=='wall' else r['gpu']['extend']['ms']
 kind='wall' if phase=='wall' else 'event'
 t={(r['rep'],r['s']):val(r) for r in rows if r['k']==3 and r['kind']==kind and r.get('timed')}
 assert len(t)==84 and min(t.values())>0
 return st.median(t[i,s]/t[i,0] for i in range(1,22))
def select(data):
 assert len(data)==8 and len({(z['plan']['group'],z['plan']['entropy']) for z in data})==4 and all(z['plan']['fold']=='0' and z['done'] for z in data)
 g={}
 for s in S:
  a={}
  for phase in ['extend','wall']:
   per={}
   for z in data:per.setdefault(z['key'],[]).append(ratio(z['rows'],s,phase))
   assert len(per)==4 and all(len(x)==2 for x in per.values())
   a[phase]=st.geometric_mean(st.geometric_mean(x) for x in per.values())
  g[s]=a
 def choice(opts):
  best=min(g[s]['extend'] for s in opts)
  return min((s for s in opts if g[s]['extend']<=1.01*best),key=lambda s:(g[s]['wall'],s))
 return dict(decision=choice(S),new=choice(S[1:]),ratio=g,rule='geomean-median / <=1% wall / splits',selection_fold=0)
def freeze(data):
 out=select(data)
 out.update(sources={p.name:h(p.read_bytes()) for p in sorted(Path('src').glob('*.py')) if p.name in ('draft_mla.py','extend_route.py','worker.py','numeric.py','numeric_mla.py','grouped.py','micro.py','paired.py','runner.py')},protocol=h(Path('frozen/protocol.json').read_bytes()),graph=dict(widths=list(range(2,17)),tp=1,bs=1,target_splits=16,deterministic=True,cache_len=32,mode='wall'))
 assert not Path('frozen/winner.json').exists()
 put('frozen/winner.json',out)
 print(out,flush=True)
