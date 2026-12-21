"""Independent, no torch, no private vectors. Check leakage, metrics, decisions and historical paired budgets."""
from pathlib import Path
import math,gzip,json,csv,sys
from collections import defaultdict
import numpy as np
D=Path(sys.argv[1])
def read(f):return json.loads((D/f).read_bytes())
def rows(f):return list(csv.DictReader(open(D/f)))
def auc(ys,p):
 n=np.sort(p[~ys]);pos=p[ys]
 return (np.searchsorted(n,pos,'left')+np.searchsorted(n,pos,'right')).sum()/(2*len(n)*len(pos))
r=read('prior_anchors.json');b=read('short.json')
meta={u['key']:u['fold'] for u in rows('inputs.csv') if u['group']=='speed32'}
l={x['prefix_sha']:x for x in rows('labels.csv') if x['eligible']=='1'}
assert len(l)==13581 and set(r)<=set(l)
mods=rows('models33.csv');assert len(mods)==144
for x in mods:
 test={u for u in meta if meta[u]==x['fold']}
 assert set(x['test_keys'].split('|'))==test and set(x['train_keys'].split('|'))==set(meta)-test
 assert int(x['train_n'])==sum(1 for z in l.values() if z['key'] not in test and (x['head']!='r3' or int(z['L'])>=2))
q=defaultdict(dict);eq=0
with gzip.open(D/'oof.jsonl.gz','rt') as src:
 header=next(src)
 for s in src:
  m,k,pos,h,p,a,t,s2,r3=json.loads(s)
  assert h not in q[m] and l[h]['key']==k and int(l[h]['before'])==pos
  assert t==float(np.float32(b[meta[k]]['cost']['32K']['q3'])) and (p>t)==a
  if s2 is not None:assert abs(s2*r3-p)<1e-7
  q[m][h]=(p,s2,r3)
assert len(q)==25 and all(x.keys()==l.keys() for x in q.values())
for x in rows('metrics.csv'):
 m=x['method'];z=x['metric'];idx={'s2':1,'r3':2}.get(z,0)
 sample=[(int(v['L']),q[m][h][idx]) for h,v in l.items() if z in ['s2','s3'] or int(v['L'])>=2]
 y,p=np.array(sample).T;Y=y>=(2 if z=='s2' else 3)
 assert len(y)==int(x['n']) and abs(auc(Y,p)-float(x['auc']))<1e-9 and abs(np.mean((p-Y)**2)-float(x['brier']))<1e-9
 eq+=1
for x in rows('offline.csv'):
 m=x['method'];z=x['mode']
 if z=='top45':hit=set(sorted(r,key=lambda h:(-q[m][h][0],h))[:45])
 elif z=='oracle':hit={h for h in r if r[h]['L']==3}
 else:hit={h for h in r if q[m][h][0]>np.float32(b[meta[r[h]['key']]]['cost']['32K']['q3'])}
 assert int(x['hits'])==sum(r[h]['L']==3 for h in hit)
 choices=[v['P3' if h in hit else 'P2'] for h,v in r.items()]
 assert abs(1e9*sum(x['n'] for x in choices)/sum(x['ns'] for x in choices)-float(x['free_tps']))<1e-9
 eq+=1
v=dict(predictors=24,folds=len(mods),predictions=sum(len(m) for m in q.values()),checks=eq,eligible=len(l),anchors=len(r))
print(v);(D/'verified_oof.json').write_text(json.dumps(v,indent=2)+'\n')
