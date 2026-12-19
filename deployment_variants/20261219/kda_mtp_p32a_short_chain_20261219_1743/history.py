import gzip,json,numpy as np,csv,sys
from collections import defaultdict, Counter
from pathlib import Path
d,a,out=map(Path,sys.argv[1:])
def rows(f):return list(csv.DictReader(open(f)))
def seq(f):return map(json.loads,gzip.open(f,'rt'))
pool=defaultdict(dict)
for r in rows(a/'strict_branches.csv'):
 i=(r['cell'].split('-')[0],r['key'],int(r['anchor']))
 pool[i].setdefault(int(r['k']),[]).append((int(r['N']),int(r['wall_ns'])*1e-9))
assert len(pool)==461
p=rows(d/'requests.csv');ranks={int(q['seq']):q for q in p}
counts=defaultdict(Counter)
for r in seq(d/'rounds.jsonl.gz'):
 q=ranks[r['seq']]
 if q['method']=='E':
  for k,L,N,pos,w,act in r['rounds']:
   assert k==2
   if q['rep']!='1' or pos+N==int(q['n']):continue
   counts[q['band']].update(['all','L%d'%L,'L%d-stop%d'%(L,act[0][1])])
meta={r['key']:r for r in rows(d/'inputs.csv')}
loc={};z={}
for j in seq(a/'natural_rounds.jsonl.gz'):
 if j['job'].endswith('-B03-r1'):
  key=j['job'][4:-7];x=j['sequence'];n=x[-1]['before']+x[-1]['N']
  assert key in meta and all(r['n']==str(n) for r in p if r['key']==key)
  # Nearest actual k=3 start to output-token octile midpoints. Do not resample duplicates.
  idx=sorted(set(min((r['before'] for r in x),key=lambda pos:abs(pos-(i+.5)*n/8)) for i in range(8)))
  loc[key]=dict(n=n,positions=idx,count=len(x))
assert len(loc)==32
for b in ('8K','32K'):
 w=np.array([np.mean([q[k] for k in range(1,16)],axis=1) for i,q in pool.items() if i[0]==b])
 def speed(ix):
  u,v=w[np.arange(len(w)),ix].sum(0)
  return u/v
 ref=speed(1);g={}
 for ks in [[1,2],[2,3],[1,2,3],list(range(1,5)),list(range(1,16))]:
  x=np.array(ks)-1;rho=ref
  for i in range(50):
   ix=x[(w[:,x,0]-rho*w[:,x,1]).argmax(1)]
   if abs(speed(ix)-rho)<1e-10:break
   rho=speed(ix)
  g[str(ks)]=(rho/ref-1)*100
 z[b]=dict(strict=len(w),oracle_pct=g,E=counts[b])
print(z,'planned',sum(q['count'] for q in loc.values()),sum(len(q['positions']) for q in loc.values()))
legacy=[]
for band in ('8K','32K'):
 speed={}
 for method in ('B','E','F'):
  rr=[q for q in p if q['method']==method and q['band']==band]
  assert len(rr)==32 and len({(q['key'],q['rep']) for q in rr})==32
  ns=sum(int(r['decode_ns']) for r in rr);tokens=sum(int(r['decode_n']) for r in rr)
  speed[method]=tokens*1e9/ns
  legacy.append(dict(band=band,method=method,decode_tokens=tokens,decode_ns=ns,rate=speed[method],delta_pct=100*(speed[method]/speed['B']-1)))
with open(out/'legacy_natural.csv','w',newline='') as fp:
 w=csv.DictWriter(fp,list(legacy[0]),lineterminator='\n');w.writeheader();w.writerows(legacy)
for name,value in [('history',z),('anchors',loc)]: (out/(name+'.json')).write_text(json.dumps(value,indent=1)+'\n')
