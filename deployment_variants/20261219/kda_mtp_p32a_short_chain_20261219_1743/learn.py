"""CPU-only short-chain logistic models and measured, fold-local break-even prices."""
import numpy as np
import sys
from shared import *
from collections import Counter
def sigmoid(a):
 return 1/(1+np.exp(-np.clip(a,-50,50)))
def train(X,y):
 mu=X.mean(0);scale=X.std(0);scale[scale<1e-6]=1
 x=np.column_stack([((X-mu)/scale).clip(-12,12),np.ones(len(X))])
 w=np.zeros(x.shape[1]);pen=np.eye(len(w));pen[-1,-1]=0
 for _ in range(80):
  prob=sigmoid(x@w)
  h=(x.T*(prob*(1-prob)))@x+pen
  step=np.linalg.solve(h,x.T@(prob-y)+pen@w)
  w-=step
  if np.abs(step).max()<1e-9:break
 assert np.isfinite(w).all() and np.abs(step).max()<1e-6
 return dict(mean=mu.tolist(),scale=scale.tolist(),coef=w[:-1].tolist(),bias=float(w[-1]))
def model_prob(x,q):
 return sigmoid(((x-q['mean'])/q['scale']).clip(-12,12)@q['coef']+q['bias'])
def observations(d):
 a=list(stream(d/'trajectory.jsonl.gz'))
 q=list(stream(d/'scan_branches.jsonl.gz'))
 for z in q:
  z['strict']=z['nested'] and z['remaining']>4 and all(r['n']==r['N'] for r in z['branches'])
  w=z['branches']
  for k in (1,2,3,0):
   t=[r for r in w if r['kind'] in ('wall','native') and (r['preset'] or 0)==k]
   assert len(t)==3 and len({(r['N'],r['L'],r['raw_hash']) for r in t})==1
   z['n'+str(k)]=t[0]['N'];z['ms'+str(k)]=sum(r['wall_ns'] for r in t)/3e6
  assert z['n0']==z['n2']
  if z['strict']:
   assert z['n2']-z['n1']==int(z['n3']>=3) and z['n3']-z['n2']==int(z['n3']==4)
 return a,q
def fit(d):
 a,q=observations(d)
 assert len(a)>0 and len({x['key'] for x in a})==32
 assert len(q)==len({x['prefix_sha'] for x in q})==254
 f=np.array([x['fold'] for x in a])
 ok=np.array([not x['terminal'] for x in a]);L=np.array([x['L'] for x in a])
 out={};sums=[];yp=[{k:r[k] for k in ('key','round_id','prefix_sha','fold','band','pos','L','N','terminal')} for r in a]
 for fold in range(4):
  tri=(f!=fold)&ok;te=f==fold
  train_keys=sorted({r['key'] for j,r in enumerate(a) if tri[j]})
  test_keys=sorted({r['key'] for j,r in enumerate(a) if te[j]})
  assert len(train_keys)==24 and len(test_keys)==8 and set(train_keys).isdisjoint(test_keys)
  x=out[str(fold)]=dict(train=train_keys,test=test_keys,cost={},models={})
  for b in ['8K','32K']:
   zz=[z for z in q if z['key'] in train_keys and z['band']==b and z['strict']]
   tt=[np.mean([r['ms'+str(k)] for r in zz]) for k in (1,2,3)]
   rho=sum(r['n2'] for r in zz)*1000/sum(r['ms2'] for r in zz)
   d12,d23=np.diff(tt)
   c=dict(n=len(zz),rho=rho,T1=tt[0],T2=tt[1],T3=tt[2],delta12=d12,delta23=d23,q2=d12*rho/1000,q3=d23*rho/1000)
   sums.append(dict(fold=fold,band=b,**c));x['cost'][b]=c
  for m in (1,2):
   y=(L>=m+1).astype(float)
   for group,fields in groups(m).items():
    if m==1 and group=='F1':continue
    X=np.asarray([[r[k] for k in fields] for r in a],float)
    key=group+'_'+str(m)
    w=x['models'][key]=dict(m=m,features=fields,n=int(tri.sum()),positive=int(y[tri].sum()),**train(X[tri],y[tri]))
    for j,p in zip(np.nonzero(te)[0],model_prob(X[te],w)):
     yp[j][key]=p
     if key=='F0_1':yp[j]['F1_1']=p
   # Predict the third with first-position features only, without peeking at position 2.
   if m==2:
    for g in ['F0','F2','F3']:
     fields=groups(1)[g];X=np.array([[r[k] for k in fields] for r in a])
     w=x['models'][g+'_early']=dict(m=1,features=fields,n=int(tri.sum()),positive=int(y[tri].sum()),**train(X[tri],y[tri]))
     for j,p in zip(np.nonzero(te)[0],model_prob(X[te],w)):yp[j][g+'_early']=p
 put(d/'short.json',out);write(d/'training_costs.csv',sums);save(d/'probabilities.jsonl.gz',yp)
 print(Counter(r['band'] for r in q if r['strict']),len(yp),int(ok.sum()))
 for t in sums:print(t['fold'],t['band'],t['n'],*[round(t[p],4) for p in ('rho','delta12','delta23','q2','q3')])
if __name__=='__main__':fit(Path(sys.argv[1]))
