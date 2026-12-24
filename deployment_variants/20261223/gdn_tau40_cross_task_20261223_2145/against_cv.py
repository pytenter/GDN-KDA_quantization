"""Per-run secondary checks against Fixed-CV1-8. Never pool repeated subjects."""
from pathlib import Path
import numpy as np,csv,sys
def read(path):
 with Path(path).open()as f:return list(csv.DictReader(f))
src,out=Path(sys.argv[1]),Path(sys.argv[2])
rng=np.random.default_rng(446)
r=read(src/'gpu0.csv')+read(src/'gpu1.csv')
eff={(x['model'],x['dataset'],x['metric']):x for x in read(src/'stats/effects.csv')if x['baseline']=='Fixed-CV1-8'}
methods=['fixed'+str(k)for k in range(1,9)]+['ar','dv','specpp','svip-tuned','svip-h16','v3','linearTau11']
result=[]
for d in ['MT','GSM','HE']:
 units=sorted(set(x['unit']for x in r if x['dataset']==d))
 fold,gpu=np.array([[int(x['fold']),int(x['gpu'])]for x in sorted((r for r in r if r['dataset']==d and r['model']=='9B' and r['method']=='ar' and r['turn']=='1'),key=lambda x:x['unit'])]).T
 w=np.ones((10001,len(units)))
 for g in (0,1):
  for f in range(4):
   ix=(fold==f)&(gpu==g);n=int(ix.sum());assert n==(2 if d=='MT' else 4)
   w[1:,ix]=rng.multinomial(n,[1./n]*n,10000)
 for m in ['9B','4B']:
  times=np.zeros((len(units),2,15))
  for x in r:
   if x['dataset']!=d or x['model']!=m:continue
   u=units.index(x['unit']);assert (gpu[u],fold[u])==(int(x['gpu']),int(x['fold']))
   times[u,:,methods.index(x['method'])]+=[float(x['decode_seconds']),float(x['seconds'])]
  assert np.all(times>0)
  choices=np.array([(w[:,fold!=f]@times[fold!=f,0,:8]).argmin(1)for f in range(4)])
  for i,name in enumerate(['decode','e2e']):
   seconds=times[:,i,:]
   cv=np.zeros((10001,2));den=np.zeros((10001,2,15))
   for g in (0,1):
    gi=gpu==g
    den[:,g]=w[:,gi]@seconds[gi]
    for f in range(4):
     ix=gi&(fold==f)
     cv[:,g]+=(w[:,ix]@seconds[ix,:8])[np.arange(len(w)),choices[f]]
   pct=(np.sqrt((cv[:,:,None]/den).prod(1))-1)*100
   ref=seconds[np.arange(len(units)),choices[:,0][fold]]
   for j,a in enumerate(methods):
    lo,hi=np.quantile(pct[1:,j],[.025,.975]);net=pct[0,j]
    if a=='linearTau11':
     q=eff[m,d,name]
     assert all(abs(float(q[k])-v)<1e-8 for k,v in zip(['gain_pct','lo95','hi95'],[net,lo,hi]))
    result.append(dict(model=m,dataset=d,metric=name,method=a,cv_k=' '.join(str(x+1)for x in choices[:,0]),gain_pct=net,lo95=lo,hi95=hi,gpu0_pct=(cv[0,0]/den[0,0,j]-1)*100,gpu1_pct=(cv[0,1]/den[0,1,j]-1)*100,wins=int(sum(seconds[:,j]<ref)),losses=int(sum(seconds[:,j]>ref)),ties=int(sum(seconds[:,j]==ref))))
with (out/'vs_cv.csv').open('w',newline='')as f:
 wr=csv.DictWriter(f,list(result[0]));wr.writeheader();wr.writerows(result)
print('verified',len(result),'contrasts with CV depth reselection in each bootstrap sample')
