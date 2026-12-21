"""All calibration, pricing and action-training rows split by original prompt folds."""
import itertools, numpy as np
from scipy.special import expit,logit
from scipy.optimize import minimize
from fit import fit,torch
from lib4 import *
from kda_r8_one_read import OLD as PRIOR
from reference import *
from math4 import KS,BANDS,curves,actions
O=D.parent/PRIOR
Z=D/'bundle';P=D/'public'
meta=md();full=frozenset(range(4))
a=read(O/'frozen/panel.json');extra=read(O/'frozen/train.json');base=read(D/'frozen/models.json')['C3']
fold=np.array([r['fold'] for r in a]);bands=np.array([r['band'] for r in a])
assert len(extra)==5756 and len(a)==246 and Counter(bands)=={'8K':127,'32K':119}
external=sorted(set(x['key'] for x in extra))
assert len(external)==128 and set(external).isdisjoint(meta)
X=np.array([r['prob'] for r in a],'f');Y0=np.array([r['L'] for r in a])[:,None];ys=(Y0>=KS).astype('f')
N=1+np.minimum(Y0,KS)
def names(S):return sorted(k for k,r in meta.items() if int(r['fold']) in S)
def group(S):return ''.join(map(str,sorted(S)))
def masks(n):return [frozenset(u) for u in itertools.combinations(sorted(full),n)]
def historical():
 r8,=[r for r in read(AZ/'results/training_all.json') if r['sha']==R8SHA]
 assert (r8['k'],r8['seed'],r8['beta'],r8['lr'],r8['updates'])==(8,446,.8,2e-5,256)
 t=np.median(np.array([r['ns'] for r in a],np.int64),2)*1e-9
 z=[{k:r8[k] for k in ['k','seed','beta','lr','updates','sha']}]
 for b,check in zip(BANDS,[(264.294,321.372,21.596),(226.268,281.295,24.319)]):
  j=bands==b
  c=curves(N[j],t[j],b,[KS])
  ans=(c[2]['tok_s'],c[-1]['tok_s'],c[-1]['delta_k3_pct'])
  assert np.allclose(ans,check,atol=.001,rtol=0)
  mx=[];fees=[]
  for f,r in base.items():
   h=r['heads']['2'];w=np.asarray(h['w'])
   assert (w[:,:4]>=0).all()
   mx.append(float(predict(np.ones(2),r['heads'],2)[3]))
   fees.append(float(min(np.diff(r['cost'][b]['charge']))))
  assert max(mx)<min(fees)
  hit=[r['L']>=4 for r in a if r['band']==b and len(actions(r['prob'],base[str(r['fold'])],b)[1])>=2]
  assert (len(hit),sum(hit))==((103,43) if b=='8K' else (96,49))
  z.append(dict(band=b,check=ans,upper=max(mx),minfee=min(fees),n2=len(hit),n4=sum(hit)))
 put(P/'prior.json',z)
def fit_base():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
 Z.mkdir(exist_ok=True);historical()
 xe=np.array([r['prob'] for r in extra],'f');ye=(np.array([r['L'] for r in extra])[:,None]>=KS).astype('f')
 for S in masks(1)+masks(2):
  tr=np.isin(fold,list(S))
  stamp=sig([names(S),external,sig([r for r in a if r['fold'] in S]),sig(extra),sha('fit.py'),446])
  p=Z/(group(S)+'-'+stamp+'.json')
  if not p.exists():
   x=np.vstack([X[tr],xe]);y=np.vstack([ys[tr],ye])
   h={str(m):fit(x[:,:m],y,446).serialize() for m in range(1,15)}
   put(p,dict(stamp=stamp,rows=len(x),heads=h,train=names(S)))
  d=read(p);assert d['stamp']==stamp and d['train']==names(S)
  print('base',group(S),d['rows'],flush=True);heads[S]=d['heads']
 for S in masks(3):
  f,=full-S;z=base[str(f)]
  assert z['test']==names({f}) and z['external']==external and set(z['train']).issubset(names(S))
  heads[S]=z['heads']
heads={}
def collect():
 panel={(r['key'],r['anchor']) for r in a}
 coverage=[];out=[]
 for key in sorted(meta):
  assert sealed('cal',key)
  u=read(D/'cal/receipts'/(key+'.json'));d=read(D/u['doc'])
  match(d,key)
  t=d['trace']['rounds'];valid=[r for r in t if d['n']-r['before']>16]
  keep=[r for r in valid if (key,r['before']) not in panel]
  for r in sorted(keep,key=lambda r:hs(f"446:{key}:{r['before']}".encode()))[:64]:
   assert r['k']==15 and r['L']+1==r['N']
   out.append(dict(key=key,anchor=r['before'],L=r['L'],prob=r['prob'],fold=int(meta[key]['fold']),band=band(meta[key])))
  coverage.append(dict(key=key,fold=meta[key]['fold'],band=band(meta[key]),total=len(t),n=d['n'],near_end=len(t)-len(valid),collision=len(valid)-len(keep),eligible=len(keep),used=min(64,len(keep))))
 assert len({(r['key'],r['anchor']) for r in out})==len(out)
 put(Z/'calibration.json',out);table(P/'calibration_coverage.csv',coverage)
 return out
def platt(p,y,names0,bands0):
 # Inputs already cross-predicted. Identity fallback per invalid band.
 u=np.array([b=='32K' for b in bands0],int)
 valid=[]
 for j in range(2):
  mask=u==j
  if len(set(names0[mask]))>=4 and len(np.unique(y[mask]))==2:valid.append(j)
 if not valid:return [[1.,0.],[1.,0.]],[],None
 ix=np.isin(u,valid);q=y[ix].astype(float);cnt=Counter(names0[ix])
 w=np.array([1./(cnt[k]*len(cnt)) for k in names0[ix]])
 x=np.column_stack([logit(np.clip(p[ix].astype(float),1e-5,1-1e-5)),u[ix]==0,u[ix]==1])
 init=np.array([1.,0.,0.])
 def objective(theta):
  z=x@theta;reg=theta-init
  return w@(np.logaddexp(0,z)-q*z)+.01*(reg@reg),((expit(z)-q)*w)@x+.02*reg
 r=minimize(objective,init,jac=True,method='L-BFGS-B',bounds=[(0,None),(None,None),(None,None)],options=dict(ftol=1e-13,gtol=1e-8,maxls=60))
 assert r.success and np.isfinite(r.fun),r.message
 return [[float(r.x[0]),float(r.x[j+1])] if j in valid else [1.,0.] for j in range(2)],valid,float(r.fun)
def fit_cal(S,long):
 rows0=[];inputs=[]
 for f in sorted(S):
  R=S-{f};z=[r for r in long if r['fold']==f]
  assert not set(names(R))&{r['key'] for r in z}
  xs=np.array([r['prob'] for r in z],'f')
  inputs.append(np.stack([predict(xs,heads[R],m) for m in range(1,15)],1))
  rows0+=z
 p=np.concatenate(inputs);y=np.array([r['L'] for r in rows0])[:,None]>=KS
 key=np.array([r['key'] for r in rows0]);bb=np.array([r['band'] for r in rows0])
 out=np.zeros((2,14,2,15));flags=[]
 for i,j in itertools.product(range(14),range(15)):
  coeff,valid,loss=platt(p[:,i,j],y[:,j],key,bb)
  out[:,i,:,j]=np.array(coeff)
  flags.append(dict(m=i+1,j=j+1,active=valid,loss=loss))
 return {b:out[i].tolist() for i,b in enumerate(BANDS)},flags

def costs():
 clocks={};logs=[]
 for p in paths('price'):
  assert sealed('price',p.stem)
  u=read(p)
  for path in u['files']:
   if not path.endswith('.cost'):continue
   d=read(D/path);key=d['key'];ix=(key,d['anchor'])
   assert ix not in clocks and len(d['wall'])==45
   clocks[ix]=[st.median(r['wall_ns'] for r in d['wall'] if r['step']==str(k)) for k in KS]
   logs+=[dict(key=key,fold=int(meta[key]['fold']),band=band(meta[key]),**r) for r in d['fees']]
 assert len(clocks)==246 and len(logs)==31*26*3
 return np.array([clocks[r['key'],r['anchor']] for r in a],np.int64)*1e-9,logs
def price(S,T,logs):
 p={}
 for b in BANDS:
  use=(bands==b)&np.isin(fold,list(S))
  c=T[use].mean(0);v=N[use].sum(0)/T[use].sum(0)
  rho=float(np.max(v))
  fees=[];signed=[]
  for step in (0,1,2):
   delta=defaultdict(list);perq=defaultdict(list)
   for r in logs:
    if r['fold'] in S and r['band']==b and r['b']==step:delta[r['key'],r['m']].append(r['on']-r['off'])
   for (q,m),arr in delta.items():
    assert len(arr)==3
    perq[q].append(st.median(arr))
   med=st.median(st.median(arr) for arr in perq.values())*1e-9
   signed.append(med);fees.append(max(0.,med))
  p[b]=dict(rho=rho,seconds=c.tolist(),charge=(c*rho).tolist(),best=int(v.argmax())+1,fees=fees,signed=signed,n=int(use.sum()))
 return p
def learn(S,arm,T,price_map,cal_map,record):
 ix=np.where(np.isin(fold,list(S)))[0];f=fold[ix];n=len(ix)
 assert set(f)==S
 rho=np.empty(n);fee=np.empty((n,3));cost=np.empty((n,15));surv=np.empty((14,n,15),'f')
 for group_id in sorted(S):
  G=S-{group_id}
  assert not set(names(G))&set(names({group_id}))
  for band0 in BANDS:
   mask=(f==group_id)&(bands[ix]==band0)
   p=price_map[G][band0]
   rho[mask]=p['rho'];fee[mask]=p['fees'];cost[mask]=p['charge']
   for t in range(14):
    q=predict(X[ix[mask]],heads[G],t+1)
    surv[t,mask]=calibrated(q,*np.asarray(cal_map[G][band0][t],'f'))
 if arm=='D0':fee*=0.
 V={};out=[None]*14;ii=np.arange(n)
 for m in range(14,0,-1):
  F,values=features(surv[m-1].astype(float),cost,m);assert F.shape==(n,35)
  k=values.argmax(1)+m-1
  lock=N[ix,k]-rho*T[ix,k];V[m]=lock.copy()
  legal=[b for b in STEPS[arm] if m+b<15]
  Y=np.zeros((n,2))
  for b in legal:Y[:,b-1]=V[m+b]-rho*fee[:,b]-lock
  def ridge(use):
   a=F[use];mu=a.mean(0);sd=a.std(0).clip(.005)
   x=((a-mu)/sd).clip(-12,12);y=Y[use];center=y.mean(0)
   w=np.linalg.solve(x.T@x+50*np.eye(35),x.T@(y-center))
   return mu,sd,w,center
  out[m-1]=[v.astype('f').tolist() for v in ridge(np.ones(n,bool))]
  for held in sorted(S):
   mask=f==held
   mu,sd,w,bias=ridge(~mask)
   gains=((F[mask]-mu)/sd).clip(-12,12)@w+bias
   for j,i in enumerate(ii[mask]):
    op,arg=choose_action(arm,m,values[i],{1:gains[j,0],2:gains[j,1]})
    if op=='CHECK':V[m][i]=V[m+arg][i]-rho[i]*fee[i,arg]
    record.append([int(ix[i]),arm,m,int(k[i])+1,op,arg,float(lock[i]),float(V[m][i]),Y[i].tolist(),gains[j].tolist()])
 return out
def main():
 if (Z/'ready.json').exists():
  assert read(Z/'ready.json')['sha']==sha(Z/'models.json')
  return
 assert (D/'ops/history.rc').read_text().strip()=='0'
 fit_base()
 long=collect();T,logs=costs()
 prices={};cal={};folds={};splits=[];flags={}
 for S in masks(2)+masks(3):
  prices[S]=price(S,T,logs)
  cal[S],flags[group(S)]=fit_cal(S,long)
  print('fit',group(S),flush=True)
 for S in masks(1)+masks(2)+masks(3):
  train=names(S);test=names(full-S)
  assert set(train).isdisjoint(test) and set(external).isdisjoint(train+test)
  splits.append(dict(mask=group(S),train=train,test=test,train_sha=sig(train),test_sha=sig(test),external_sha=sig(external),base_sha=sig(heads[S]),cal_sha=sig(cal.get(S)),price_sha=sig(prices.get(S)),oof=[dict(held=j,train=group(S-{j})) for j in sorted(S) if len(S)>1]))
 for S in masks(3):
  f,=full-S;record=[]
  models={arm:learn(S,arm,T,prices,cal,record) for arm in ('B','C','D','D0')}
  folds[str(f)]=dict(base=sig(heads[S]),prices=prices[S],cal=cal[S],d2=models,train=names(S),test=names({f}))
  put(Z/f'ledger{f}.json',record)
 put(Z/'all.json',{group(S):dict(prices=prices[S],cal=cal[S]) for S in prices})
 put(P/'splits.json',splits);put(P/'flags.json',flags)
 put(Z/'models.json',folds)
 # Check independent CPU semantics, poison unobserved tails and test CPU masks.
 ref=[]
 for r in a:
  f=str(r['fold']);b=r['band'];x=r['prob']
  for arm in ARMS:
   k,path=route(x,base[f],folds[f],b,arm)
   m=path[-1][0];assert route(x[:m],base[f],folds[f],b,arm)==route(x[:m]+[1.0]*(15-m),base[f],folds[f],b,arm)==(k,path)
   ref.append([r['key'],r['anchor'],arm,k,path])
 put(Z/'cpu.json',ref)
 digest=dict(sha=sha(Z/'models.json'),cpu=sha(Z/'cpu.json'),base=sha(D/'frozen/models.json'),script=sha(D/'train43.py'),calibration=sha(Z/'calibration.json'),sources={s:sha(D/s/'sources.json') for s in ('price','cal','gateB','panel','naturalA','naturalB')},ncal=len(long),n=len(ref),complete=time.time())
 put(Z/'ready.json',digest);print('FROZEN',digest['sha'],len(long),flush=True)
if __name__=='__main__':main()
