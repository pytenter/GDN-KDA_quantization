"""Offline computations with no runtime inputs except experiment rows."""
import numpy as np
from lib4 import *
S=['C0','C1','C2','C3']
BANDS=['8K','32K']
KS=np.arange(1,16)
def opt(n,t,domain):
 ix=np.array(domain)-1
 a=n[:,ix];b=t[:,ix]
 r=0.;ii=np.arange(len(a))
 for it in range(100):
  j=(a-b*r).argmax(1)
  z=a[ii,j].sum()/b[ii,j].sum()
  if abs(z-r)<1e-10:break
  r=z
 else:raise ArithmeticError()
 # Independent feasibility check: sum(max(N - rate*T)) >= 0
 lo,hi=0.,float(np.max(a/b))+1
 for _ in range(70):
  mid=(lo+hi)*.5
  if np.max(a-b*mid,1).sum()>=0:lo=mid
  else:hi=mid
 assert abs(z-lo)<1e-7
 return ix[j]+1,z
def curves(n,t,b,domains):
 assert n.shape==t.shape and n.shape[1]==15 and (t>0).all()
 ii=np.arange(len(n));speed=n.sum(0)/t.sum(0);best=speed.max()
 oracle=opt(n,t,KS)[1];out=[]
 def add(k,label,kind):
  v=n[ii,k-1];z=t[ii,k-1];r=v.sum()/z.sum()
  out.append(dict(band=b,method=label,kind=kind,prefixes=len(n),total_N=int(v.sum()),seconds=z.sum(),tok_s=r,
   best_fixed=int(speed.argmax()+1),delta_best_pct=100*(r/best-1),delta_k3_pct=100*(r/speed[2]-1),
   share_pct=100*(r-best)/(oracle-best) if kind=='oracle' and oracle>best+1e-10 else 'NA',
   budget_us=1e6*(v.sum()/best-z.sum())/len(n),mean_k=k.mean(),mean_N=v.mean(),
   **{f'k{j}':int((k==j).sum()) for j in KS}))
 for k in KS:add(np.full(len(t),k),str(k),'fixed')
 for family in domains:add(opt(n,t,family)[0],','.join(map(str,family)),'oracle')
 return out
def regress():
 r4=rows(D/'r4.csv')
 for b,want in zip(BANDS,[(12.840,18.851),(13.497,19.025)]):
  for a in ['A','R4']:
   x=[r for r in r4 if r['arm']==a and r['band']==b]
   assert all(r['m']=='1' and r['selected']=='2' for r in x)
   if a=='A':continue
   n=np.array([int(r['N']) for r in x]).reshape(-1,15)
   t=np.array([float(r['wall_med_ms'])*1e-3 for r in x]).reshape(-1,15)
   tab=curves(n,t,b,[[2,3,4,5],list(range(1,16))])
   got=[round(x['delta_best_pct'],3) for x in tab[-2:]]
   print('R4',b,got)
   assert np.allclose(got,want,rtol=0,atol=.001)
def predict(x,head,m):
 mu,sd,w,b=[np.asarray(head[str(m)][k],np.float32) for k in ['mean','std','w','b']]
 z=np.clip((np.asarray(x,dtype=np.float32)[...,:m]-mu)/sd,-12,12)@w+b
 return np.minimum.accumulate(1/(1+np.exp(-np.clip(z,-40,40))),axis=-1)
def actions(x,model,b):
 trace=[];cost=np.array(model['cost'][b]['charge'],np.float32)
 for m in range(1,15):
  p=predict(x,model['heads'],m)
  k=int(np.argmax((1+p.cumsum()-cost)[m-1:]))+m
  lock=k<=m+1
  trace.append([m,k,m+1 if lock else -1])
  if lock:return m+1,trace
 raise ValueError
def scan(z,f,b,tag,emp):
 h=z['heads'];cost=np.array(z['cost'][b]['charge']);price=np.diff(cost)
 x=np.linspace(0.,1.,10001)[:,None]
 p=predict(x,h,1)
 best=(1+p.cumsum(1)-cost).argmax(1)+1
 end=predict(np.array([[0],[1]]),h,1)
 signs=np.sign(h['1']['w'][0][:3])
 upper=np.max(end[:,:3],0).min()
 assert h['1']['std'][0]>0 and np.allclose(price,price[0],atol=1e-6)
 if tag=='C0':
  assert .3139<=upper<=.321 and upper<min(price) and np.all(best<=2)
  assert min(price)>=(.447 if b=='8K' else .391)
 first=(1+predict(emp,h,1).cumsum(1)-cost).argmax(1)+1
 return dict(band=b,fold=f,method=tag,grid=10001,weight_signs=str(signs.tolist()),P3_max_grid=p[:,2].max(),P3_upper=upper,
  proved_all_lock2=int(upper<min(price)),charge_3=price[1],min_best=int(best.min()),max_best=int(best.max()),grid_continue_pct=100*np.mean(best>=3),
  real_n=len(emp),real_p1_min=emp[:,0].min(),real_p1_max=emp[:,0].max(),real_continue_pct=100*np.mean(first>=3))
if __name__=='__main__':
 regress();old=read(Y/'results/models.json')
 for f,z in old.items():
  for b in BANDS:
   r=scan(z,f,b,'C0',np.array([[0],[1]]));print(f,b,r['P3_upper'],r['charge_3'])
