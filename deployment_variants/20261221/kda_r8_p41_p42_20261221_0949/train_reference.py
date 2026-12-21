from pathlib import Path
import csv,json,hashlib,sys
from collections import Counter
from policy import METHODS,select,test
import numpy as np
from fit import fit,torch
def read(p):return list(csv.DictReader(open(p)))
def dump(p,x):Path(p).write_text(json.dumps(x,indent=1,sort_keys=True,allow_nan=False)+'\n')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,a):
 with open(p,'w',newline='') as f:
  w=csv.DictWriter(f,list(a[0]));w.writeheader();w.writerows(a)
def arrays(path):
 X={};Y={};T={};keys={};idx=lambda r:(r['key'],int(r['anchor']))
 for r in read(path/'features.csv'):
  if r['strict']!='1':continue
  ix=idx(r);keys[ix]=r
  assert r['aligned']==r['argmax_checked']=='1' and r['clipped']=='0' and int(r['remaining'])>=16
  z=X.setdefault(ix,{})
  m=int(r['m']);assert m not in z
  z[m]=float(r['max_probability'])
 for r in read(path/'labels.csv'):
  if r['strict']!='1':continue
  ix=idx(r);k=int(r['k'])
  assert r['chain_same']=='1' and keys[ix]['prefix_sha']==r['prefix_sha']
  z=Y.setdefault(ix,{});assert k not in z
  z[k]=int(r['L']);assert int(r['N'])==z[k]+1
 for r in read(path/'strict_branches.csv'):
  ix=idx(r);k=int(r['k']);rep=int(r['repeat'])
  assert int(r['L'])==Y[ix][k] and r['kind']=='wall'
  z=T.setdefault(ix,{});assert (k,rep) not in z
  z[k,rep]=int(r['wall_ns'])*1e-9
 ids=sorted(keys);K=range(1,16)
 assert len(ids)==461 and len(set(keys[i]['prefix_sha'] for i in ids))==len(ids)
 assert all(len(T[i])==45 and len(Y[i])==len(X[i])==15 for i in ids)
 x=np.array([[X[i][j] for j in K] for i in ids],np.float32)
 y=np.array([[Y[i][j] for j in K] for i in ids])
 assert (y==np.minimum(y[:,-1:],np.arange(1,16))).all()
 t=np.array([[[T[i][k,r] for r in (1,2,3)] for k in K] for i in ids])
 return [keys[i] for i in ids],x,y+1,t
def grade(p,y):
 y=y.astype('float64');p=p.astype('float64').clip(1e-7,1-1e-7)
 a=p[y>0];b=p[y==0];auc=None
 if len(a) and len(b):
  b=np.sort(b);auc=float((np.searchsorted(b,a,'left')+np.searchsorted(b,a,'right')).mean()/2/len(b))
 return dict(n=len(y),positive=int(y.sum()),BCE=float(-(y*np.log(p)+(1-y)*np.log1p(-p)).mean()),Brier=float(np.square(y-p).mean()),AUROC=auc)
def train(path,out):
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
 rows,x,n,clock=arrays(path);t=clock.mean(2)
 meta=read(out/'inputs.csv');d={r['key']:r for r in meta}
 assert len(d)==32 and all(d[r['key']]['fold']==r['fold'] for r in rows)
 fold=np.array([int(r['fold']) for r in rows]);band=np.array([r['cell'].split('-')[0] for r in rows])
 target=(n==np.arange(2,17)).astype('f')
 extra=read(out/'extra_features.csv') if '--extra' in sys.argv else []
 assert not {r['key'] for r in extra}&set(d)
 assert len(set((r['key'],r['anchor']) for r in extra))==len(extra)
 xe=np.array([[float(r[f'p{j}']) for j in range(1,16)] for r in extra],dtype='f').reshape(-1,15)
 ye=(np.arange(1,16)<=np.array([int(r['L']) for r in extra])[:,None]).astype('f')
 pr=np.zeros((len(rows),14,15),dtype='f');models={};fees=np.zeros_like(t);costs=[]
 for f in range(4):
  tr=fold!=f;te=~tr
  trainkeys=sorted(set(r['key'] for r in rows if int(r['fold'])!=f));testkeys=sorted(k for k in d if int(d[k]['fold'])==f)
  assert len(testkeys)==8 and not set(trainkeys)&set(testkeys)
  heads={};cost={}
  for m in range(1,15):
   model=fit(np.vstack([x[tr,:m],xe[:,:m]]),np.vstack([target[tr],ye]),446)
   heads[str(m)]=model.serialize()
   pr[te,m-1]=np.minimum.accumulate(model.predict(x[te,:m]),axis=1)
  for b in ('8K','32K'):
   a=tr&(band==b);z=np.arange(1,16);means=t[a].mean(0)
   speed=n[a].sum(0)/t[a].sum(0);rho=float(speed.max());slope,base=np.polyfit(z,means,1)
   linear=base+slope*z
   assert base>0 and slope>0 and 10<rho<1000
   fees[te&(band==b)]=rho*linear
   cost[b]=dict(seconds=linear.tolist(),charge=(rho*linear).tolist(),rho=rho)
   costs.append(dict(fold=f,band=b,n=int(a.sum()),intercept_s=base,slope_s=slope,rho_tok_s=rho,ref_k=int(speed.argmax()+1),rmse_ms=float(np.sqrt(np.mean((linear-means)**2))*1000)))
  models[str(f)]=dict(train=trainkeys,external=sorted(set(r['key'] for r in extra)),test=testkeys,n_train=int(tr.sum()+len(extra)),n_p2=int(tr.sum()),n_test=int(te.sum()),heads=heads,cost=cost)
 assert (pr>0).all() and (fees>0).all()
 dump(out/'models.json',models);save(out/'costs.csv',costs)
 metrics=[]
 for m in range(1,15):
  for j in range(m,16):
   metrics.append(dict(observed=m,j=j,**grade(pr[:,m-1,j-1],target[:,j-1])))
 save(out/'predictions.csv',metrics)
 a,b=np.triu_indices(14,1,m=15)
 summary=grade(pr[:,a,b].flatten(),target[:,b].flatten())
 check=test()
 dump(out/'training.json',dict(F1b='draft max softmax at positions 1..m',label='unconditional P(L>=j), j=1..15; cumulative minimum',strict=len(rows),keys=len(set(r['key'] for r in rows)),excluded=470-len(rows),extra=len(extra),extra_prompts=len(set(q['key'] for q in extra)),extra_positive=ye.sum(0).tolist(),extra_sha=sha(out/'extra_features.csv') if extra else None,future=summary,source={f:sha(path/f) for f in ('features.csv','labels.csv','strict_branches.csv')},model_sha256=sha(out/'models.json'),seed=446,optimizer='GDN AdamW 31 epochs, batch 192, lr .017, decay .12',unit='seconds + tokens/s',action_checks=check,torch=torch.__version__))
 save(out/'oof_actions.csv',[dict(key=r['key'],anchor=r['anchor'],fold=r['fold'],band=band[i],method=code,k=k,checks=m,N=n[i,k-1],wall_s=t[i,k-1]) for i,r in enumerate(rows) for code in 'CDEF' for k,m in [select(pr[i],fees[i],code)]])
 dump(out/'methods.json',METHODS)
 print(check,summary,costs[0],Counter(r['k'] for r in read(out/'oof_actions.csv')))
if __name__=='__main__':train(Path('frozen'),Path('results'))
