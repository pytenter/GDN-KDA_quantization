"""Recompute the holdout comparisons on CPU, including SVIP, both clocks and geometric means."""
from pathlib import Path
import csv,math,sys,collections,json
import numpy as np
root=Path(sys.argv[1])
sh=root/'share'
def read(path):
 with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def eq(x,y):assert math.isclose(float(x),float(y),abs_tol=1e-8,rel_tol=1e-9),(x,y)
def save(path,rows):
 with path.open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
plan={e['id']:e for e in read(root/'panel/manifest.csv')}
records=read(sh/'timings.csv')
assert len(records)==5120 and sum(r['arm']=='ar' for r in records)==480 and all(r['ids_equal']=='1' for r in records)
labels=json.loads((sh/'protocol.json').read_text())['arms']
methods=['ar','fixed_dev','dv','specpp','svip-tuned','owo','ucbspec','single104']
table={(x['model'],x['dataset'],x['arm']):x for x in read(sh/'rates.csv')}
effects={(x['model'],x['dataset'],x['control'],x['clock']):x for x in read(sh/'effects.csv')}
order={(x['model'],x['dataset'],x['control'],x['order']):x for x in read(sh/'ordering.csv')}
data=collections.defaultdict(dict)
for r in records:
 if r['phase']!='02_holdout':continue
 key=(r['model'],r['dataset'],r['unit']);assert r['arm'] not in data[key]
 data[key][r['arm']]=r
assert len(data)==320
s={}; results=[]; metrics={'decode':('decode_tokens','decode_seconds'),'e2e':('output_tokens','seconds')}
for m in ('9B','4B'):
 for metric,(n,t) in metrics.items():
  ds=[]
  for d in ('RB','AH','GM'):
   if d!='GM':
    v={u:rec for (mm,dd,u),rec in data.items() if (mm,dd)==(m,d)}
    assert len(v)==80
    for a in methods:
     s[m,d,metric,a]=sum(int(q[a][n]) for q in v.values())/math.fsum(float(q[a][t]) for q in v.values())
     eq(s[m,d,metric,a],table[m,d,a][metric+'_tps'])
    times=np.zeros((50000,len(methods)))
    rng=np.random.default_rng(4461+int(d=='AH'))
    blocks=collections.defaultdict(list)
    for u in sorted(v):blocks[plan[u]['stratum'] if d=='RB' else 'all'].append(u)
    for st,us in sorted(blocks.items()):
     matrix=np.array([[float(v[u][a][t]) for a in methods] for u in us])
     times+=rng.multinomial(len(us),[1/len(us)]*len(us),size=50000)@matrix
    draws=times/times[:,[-1]];ds.append(draws)
   else:
    draws=np.sqrt(ds[0]*ds[1])
    for a in methods:s[m,d,metric,a]=math.sqrt(s[m,'AH',metric,a]*s[m,'RB',metric,a])
   for i,a in enumerate(methods[:-1]):
    item=effects[m,d,a,metric];dl=s[m,d,metric,'single104'];ctl=s[m,d,metric,a]
    for f,x in [('control_tps',ctl),('dl_tps',dl),('gain_pct',100*(dl/ctl-1)),('delta_tps',dl-ctl)]:eq(item[f],x)
    q=np.quantile(100*(draws[:,i]-1),[.025,.975,.025/4,1-.025/4])
    eq(q[0],item['lo95']);eq(q[1],item['hi95'])
    if d!='GM' and a=='fixed_dev' and metric=='decode':
     eq(q[2],item['lo_family4']);eq(q[3],item['hi_family4'])
    if metric=='decode' and a in ('fixed_dev','svip-tuned'):
     oo=[order[m,dd,a,'all'] for dd in (('RB','AH') if d=='GM' else (d,))]
     wins=sum(int(x['wins']) for x in oo);total=sum(int(x['eligible']) for x in oo)
     print(m,d,a,*(format(float(item[k]),'.3f') if item[k] else '—' for k in ['control_tps','dl_tps','delta_tps','gain_pct','lo95','hi95','lo_family4','hi_family4']),f"{float(effects[m,d,a,'e2e']['gain_pct']):.3f}",f'{wins}/{total}')
for metric in metrics:
 for a in methods:
  row=dict(clock=metric,method=labels[a])
  for m in ('9B','4B'):
   for d in ('RB','AH','GM'):row[m+' '+d]=f'{s[m,d,metric,a]:.3f}'
  results.append(row)
  if metric=='decode': print(*row.values())
save(root.parent/'八方法吞吐对照.csv',results)
print('PASS 32 method cells, 84 contrasts with 95% paired intervals, 4 multiplicity-adjusted comparisons.')
