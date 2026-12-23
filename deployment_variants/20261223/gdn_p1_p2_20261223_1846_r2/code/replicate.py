"""Independent paired estimator, inverse-time ratios with matched delivery counts."""
import numpy as np, csv, json, itertools
from collections import defaultdict
from pathlib import Path
def recompute(rows,phase):
 strata=defaultdict(set)
 for r in rows:strata[r['gpu'],r['context'],r['entropy']].add(r['key'])
 rng=np.random.Generator(np.random.PCG64(446))
 weights={}
 for layer in sorted(strata):
  keys=sorted(strata[layer])
  assert len(keys)==4
  draw=rng.multinomial(4,[.25]*4,10000)
  for j,k in enumerate(keys):weights[k]=np.r_[1,draw[:,j]]
 assert len(strata)==8 and len(weights)==32
 out={}
 tests={'P1':[('B','A')],'P2':[('FULL40','STATIC40'),('NOEXT40','NOLOCK40'),('FULL40','NOEXT40'),('FULL40','NOLOCK40')],'OLD':[('M1','STATIC'),('C500','NOLOCK'),('M1','C500')]}[phase]
 for model in ('9B','4B'):
  for a,b in tests:
   for metric,t,n in [('decode','decode_seconds','decode_tokens'),('e2e','seconds','output_tokens')]:
    cells=defaultdict(lambda:np.zeros((2,10001)))
    keyed=defaultdict(lambda:np.zeros((2,2)))
    for r in rows:
     if r['model']!=model or r['arm'] not in (a,b):continue
     idx=int(r['arm']==b)
     keyed[r['key']][idx]+=[float(r[t]),int(r[n])]
     cells[r['gpu'],r['context']][idx]+=weights[r['key']]*float(r[t])
    assert len(keyed)==32 and len(cells)==4 and all(v[0,1]==v[1,1]>0 for v in keyed.values())
    wtl=[int(sum(np.sign(v[1,0]-v[0,0])==i for v in keyed.values()))for i in (1,0,-1)]
    inv=100*(np.prod([u[1]/u[0] for u in cells.values()],axis=0)**.25-1)
    ci=np.percentile(inv[1:],[2.5,97.5],method='linear').tolist()
    bonf=np.percentile(inv[1:],[5/12,100-5/12],method='linear').tolist() if phase=='P2' and (a,b)!=tests[-1] and metric=='decode' else []
    out.setdefault(model,{}).setdefault(a+'/'+b,{})[metric]=dict(gain_pct=float(inv[0]),ci95_pct=ci,prompt_wtl=wtl,bonferroni6_pct=bonf)
 return out
def cross(rows,phase,reference):
 out=recompute(rows,phase)
 for model,bycomp in out.items():
  for comp,metrics in bycomp.items():
   for metric,x in metrics.items():
    y=reference['models'][model][comp][metric]
    for key,value in x.items():
     if key=='bonferroni6_pct' and not value:continue
     np.testing.assert_allclose(value,y[key],rtol=0,atol=1e-9)
 return out
if __name__=='__main__':
 import sys
 path=Path(sys.argv[1])
 for phase in ['P1','P2']:
  base=path/phase
  if not base.exists():continue
  print(phase,json.dumps(cross([r for i in '01' for r in csv.DictReader(open(base/f'gpu{i}.csv'))],phase,json.loads((base/'stats.json').read_text()))))
