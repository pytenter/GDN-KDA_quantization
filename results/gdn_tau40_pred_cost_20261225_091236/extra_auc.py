"""Extra paired AUROC intervals at m=2. Run with the folder containing the verified public CSVs."""
from pathlib import Path
import sys,csv,gzip,numpy as np,collections
root=Path(sys.argv[1])
def rows(n):
 with open(root/(n+'.csv'),newline='') as f:return list(csv.DictReader(f))
def select(tbl,model,band):
 return [r for r in tbl if r['model']==model and r['dataset']==band]
with gzip.open(root/'scores.csv.gz','rt',newline='') as f:
 scores=[r for r in csv.DictReader(f) if r['m']=='2']
tasks=rows('timings')
errors=rows('brier')
metrics=rows('prediction')
rng=np.random.default_rng(446)
B=10000
def draw(rows):
 cells=[(int(t['gpu']),t['stratum']) for t in rows]
 W=np.zeros((B+1,len(rows)))
 W[0]=1.
 for s in sorted(set(cells)):
  idx=[j for j,v in enumerate(cells) if v==s]
  W[1:,idx]=rng.multinomial(len(idx),np.full(len(idx),1/len(idx)),size=B)
 return W
def curve(key,obs,labels,ix,w):
 sc=np.array([float(r[key]) for r in obs])
 q=len(w[0])
 pos=[sc[(ix==j)&labels] for j in range(q)]
 neg=[np.sort(sc[(ix==j)&~labels]) for j in range(q)]
 u=np.array([[.5*(np.searchsorted(n,p,side='left').sum()+np.searchsorted(n,p,side='right').sum()) for n in neg]for p in pos])
 count=(w@np.array(list(map(len,pos))))*(w@np.array(list(map(len,neg))))
 auc=np.divide(np.einsum('bi,ij,bj->b',w,u,w),count,out=np.full_like(count,np.nan),where=count>0)
 b=(w@np.bincount(ix,weights=(labels-sc)**2,minlength=q))/(w@np.bincount(ix,minlength=q))
 return auc,b
def ci(x):return np.nanquantile(x[1:],[.025,.975])
out=[]
for m in ['9B','4B']:
 for band in ['8K','32K']:
  t=select(tasks,m,band)
  ar=sorted([r for r in t if r['stage']=='baseAR'],key=lambda r:r['unit'])
  assert len(ar)==16
  w=draw(ar)
  _=draw(sorted([r for r in t if r['stage']=='costAR'],key=lambda r:r['unit']))
  obs=select(scores,m,band)
  keys=[r['unit'] for r in ar]
  ix=np.array([keys.index(r['unit']) for r in obs]);y=np.array([bool(int(r['hit'])) for r in obs])
  s={a:curve(a,obs,y,ix,w) for a in ['F0-CF','F1b-CF','FULL40','STATIC40']}
  p=select(metrics,m,band)
  for r in p:
   if r['m']=='2':
    auc,brier=s[r['arm']]
    assert abs(auc[0]-float(r['auroc']))<1e-6 and abs(brier[0]-float(r['brier']))<1e-6 and len(y)==int(r['points'])
  d=s['F1b-CF'][0]-s['F0-CF'][0]
  b=s['F0-CF'][1]-s['F1b-CF'][1]
  orow=next(r for r in select(errors,m,band) if r['m']=='2')
  assert np.allclose([b[0],*ci(b)],[float(orow[k]) for k in ('F0_minus_F1b_brier','lo95','hi95')],rtol=0,atol=1e-6)
  out.append([m,band,len(y),int(y.sum()),int(np.isfinite(d[1:]).sum()),d[0],*ci(d),b[0],*ci(b)])
with open(sys.argv[2],'x',newline='')as f:
 writer=csv.writer(f)
 writer.writerow('model,band,points,hits,valid_auc_bootstraps,auc_F1b_minus_F0,auc_lo,auc_hi,brier_F0_minus_F1b,brier_lo,brier_hi'.split(','))
 writer.writerows(out)
