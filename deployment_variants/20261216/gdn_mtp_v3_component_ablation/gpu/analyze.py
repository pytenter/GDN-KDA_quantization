"""Offline receipts analysis. Optional external grading JSON maps request IDs to scores."""
import sys,json,csv,collections,hashlib
from pathlib import Path
import numpy as np
base=Path(sys.argv[1]);grade=json.loads(Path(sys.argv[2]).read_text()) if len(sys.argv)>2 else {}
def read(p):return json.loads(p.read_text())
def save(name,z):
 if not z:return
 with (base/name).open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(z[0]));w.writeheader();w.writerows(z)
data=[];bn=collections.defaultdict(list);out=[];forks=[]
for p in sorted(base.glob('*/requests/*.json')):
 mode,card,repeat=p.parents[1].name.split('-')
 if mode not in ('natural','stress'):continue
 a=read(p);r=p.parents[1]/'rounds'/p.name
 assert a['rounds_sha256']==hashlib.sha256(r.read_bytes()).hexdigest()
 q=read(r)
 assert all(s['verify_width']==s['k']+1 for s in q)
 bn[mode,a['group'],card,a['key'],repeat].append(a)
for key,rr in bn.items():
 ref=next(r for r in rr if r['method']=='v3')
 for r in rr:
  assert r['input_sha256']==ref['input_sha256']
  a,b=ref['ids'],r['ids']
  diff=next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),min(len(a),len(b)) if len(a)!=len(b) else None)
  data.append(dict(mode=key[0],group=key[1],gpu=key[2],prompt=key[3],repeat=key[4],method=r['method'],identical=diff is None,first_mismatch_0=diff,eos=r['finish']['type']=='stop',cap=r['finish']['type']=='length',out=len(b),n=r['decode_tokens'],dt=r['decode_seconds'],seconds=r['seconds'],rounds=r['rounds'],quality=grade.get(r['rid'])))
for p in sorted(base.glob('fork-*/cross/*.json')):
 forks.extend(read(p))
for mode,g,method in sorted(set((d['mode'],d['group'],d['method']) for d in data)):
 r=[a for a in data if (a['mode'],a['group'],a['method'])==(mode,g,method)]
 q=[a['quality'] for a in r if a['quality'] is not None]
 total=lambda k:sum(a[k] for a in r)
 out.append(dict(mode=mode,group=g,method=method,count=len(r),tok_s=total('n')/total('dt'),seconds=total('seconds')/len(r),output=total('out')/len(r),eos=total('eos')/len(r),capped=total('cap')/len(r),equal_v3=total('identical')/len(r),per_round=(total('out')-len(r))/max(total('rounds'),1),graded=len(q),quality=np.mean(q) if q else None))
save('summary.csv',out);save('requests.csv',data);save('forks.csv',forks)
pairs=[]
for mode in ['natural','stress','fork']:
 for g in ['speed8','speed32']:
  totals=collections.defaultdict(lambda:np.zeros(4))
  for d in (forks if mode=='fork' else data):
   if d.get('mode',mode)!=mode or d['group']!=g or d['method'] not in ('lean','double'):continue
   k=d.get('key',d.get('prompt'));t=d['t_ns']*1e-9 if mode=='fork' else d['dt']
   off=0 if d['method']=='lean' else 2
   totals[k][off:off+2]+=[d['n'],t]
  if not totals:continue
  a=np.stack(list(totals.values()));assert (a[:,1::2]>0).all()
  def ratio(x):return x[...,0]*x[...,3]/x[...,1]/x[...,2]
  rng=np.random.default_rng(162026);samples=rng.multinomial(len(a),np.full(len(a),1/len(a)),size=10000)@a
  pairs.append(dict(mode=mode,group=g,n_prompt=len(a),ratio=ratio(a.sum(0)),lower_onesided=np.quantile(ratio(samples),.05)))
save('pairs.csv',pairs)
