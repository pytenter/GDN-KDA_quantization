"""Short independent development data only. Resample all windows of the same document together."""
from runner import rows,put
from pathlib import Path
import numpy as np
root=Path("private/paired")
data={q:{(r['doc'],r['first_unknown']):int(r['L15']) for r in rows(root/q/'dev.csv')} for q in ('A','S1','R4')}
keys=sorted(data['A'])
assert all(sorted(x)==keys for x in data.values())
docs=sorted(set(x[0] for x in keys))
counts=np.random.default_rng(446).multinomial(len(docs),[1/len(docs)]*len(docs),size=10000)
w=counts[:,[docs.index(x[0]) for x in keys]]
denom=w.sum(1)
info=dict(documents=len(docs),starts=len(keys),statistics={})
for m in ('L5','L15','1','2','3','4','5'):
 t={q:np.array([min(int(m[1:]),x[k]) if m.startswith('L') else int(x[k]>=int(m)) for k in keys]) for q,x in data.items()}
 z={q:float(v.mean()) for q,v in t.items()}
 for q in ('A','S1'):
  u=t['R4']-t[q];z['R4-'+q]=[float(u.mean()),*np.quantile((w@u)/denom,[.025,.975]).tolist()]
 info['statistics'][m]=z
 print(m,[round(y,4) for y in z['R4-S1']])
put('results/dev_summary.json',info)
