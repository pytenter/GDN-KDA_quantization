"""Finite-horizon policies. No time or accepted labels are exposed to decide()."""
from first import *
from scipy.special import xlogy
from dataclasses import dataclass,asdict,replace
from hashlib import sha256
from functools import lru_cache
@dataclass(frozen=True)
class Rule:
 mode:str='D2'
 feat:str='F12'
 cost:str='C9'
 steps:tuple=(1,2)
 risk:float=.15
 lock:bool=True
 low:int=1
 cap:int=15
 first:int=1
 fee:float=-1
 groupfit:bool=False
 def id(self):return sha256(str(self).encode()).hexdigest()[:16]
 def heads(self):return self.mode.startswith('D') or self.mode in ['S11','S12']
 def schedule(self):
  if self.heads() or self.mode=='legacy':return list(range(self.first,self.cap))
  j=int(self.mode[1:])
  if j<=2:return [max(j+1,self.first)]
  if j<=6 or j==10:return list(range(self.first,self.cap,1 if j==10 else j-2))
  a={7:[1,2,4,8,12],8:[1,3,6,10,14],9:[3,6,9,12]}[j]
  return sorted(set([max(self.first,a[0])]+[m for m in a if self.first<m<self.cap]))
 def slots(self):
  if self.mode=='S10':return self.schedule()
  return self.schedule()
def clock(j):return T if j<0 else (T*3-H[:,:,j])/2
@lru_cache(256)
def price(g,b,j):
 i=I(g,b);t=clock(j)[i];c=t.mean(0);r=Y[i].sum(0)/t.sum(0)
 center=ctx[i].mean();x=(ctx[i]-center)/1e4;beta=(x@t)/(x@x+5.)
 mat=spec(g,0)
 return dict(rho=r.max(),depth=int(r.argmax()+1),c=c,linear=np.polyval(np.polyfit(z,c,1),z),beta=beta,center=center,delta=np.array(mat['delta']),fee=np.array(mat['fee']))
def choose_price(g,b,j):
 if g=='all':return {h:price(h,b,j) for h in GG}
 return {h:price(g,b,j) for h in GG}
def data_price(q,pr,i):
 sel=G[i]==g8
 def get(k):
  a,b=pr[g8][k],pr[g32][k]
  return np.where(sel[:,None],a,b) if np.ndim(a) else np.where(sel,a,b)
 c=get('linear' if q.cost=='C5' else 'c')
 if q.cost=='C8':c=c+get('beta')*((ctx[i]-get('center'))/1e4)[:,None]
 return c,get('rho'),get('depth'),sel
def delta(pr,sel,m,k):
 return np.where(sel,pr[g8]['delta'][m,k],pr[g32]['delta'][m,k])
def fee(q,pr,sel,b):return np.where(sel,pr[g8]['fee'][b],pr[g32]['fee'][b]) if q.fee<0 else np.full(len(sel),q.fee*1e-6)
@lru_cache(16)
def cross(feat,b,g,groupfit):
 ii=I(g,b);p=np.empty((len(ii),14,15),'f')
 for f in np.unique(F[ii]):
  tr=b^(1<<int(f));ix=F[ii]==f
  assert tr>0 and not set(ID[I(g if groupfit else 'all',tr)])&set(ID[ii[ix]])
  p[ix]=pred(feat,tr,g if groupfit else 'all')[ii[ix]]
 return p
def ridge(x,y,reg):
 mu=x.mean(0);sig=x.std(0).clip(.005);zz=((x-mu)/sig).clip(-12,12)
 a=y.mean(0);w0=np.linalg.solve(zz.T@zz+np.eye(x.shape[1])*reg,zz.T@(y-a))
 return (mu,sig,w0,a)
def predict(st,x):
 a,b,w0,t=st
 return ((x-a)/b).clip(-12,12)@w0+t
def learn(q,x,pay,net,grp):
 y=pay if q.mode=='D1' else net
 if q.mode in ('S11','S12'):
  edges=np.quantile(x,[.33,.67]);s=np.searchsorted(edges,x,side='right')
  tab=np.stack([y[s==j].mean(0) if (s==j).sum()>=8 else y.mean(0) for j in range(3)])
  return edges,tab
 if q.mode=='D3':
  a=y.mean(1,keepdims=True);l=ridge(x,a,50);r=ridge(x,y-a,200)
  return (*l[:2],l[2]+r[2],l[3]+r[3])
 st=ridge(x,y,50)
 if q.mode=='D4' and q.risk:
  e=np.empty_like(y)
  for k in [0,1]:
   v=(grp%2==k)
   e[v]=(predict(ridge(x[~v],y[~v],50),x[v])-y[v])**2
  r=ridge(x,e,250)
  st=(*st[:2],np.c_[st[2],r[2]],np.r_[st[3],r[3]])
 return st
def choose(q,model,x,opts,v,k):
 if q.mode in ('S11','S12'):
  edges,tab=model;r=tab[np.searchsorted(edges,x,side='right')]
 else:
  r=predict(model,x)
  if q.mode=='D1':r-=v[:,None]
  if q.mode=='D4' and q.risk:
   a,risk=np.hsplit(r,2);r=a-q.risk*np.sqrt(risk.clip(0))
 return np.where(r.max(1)>0,-np.array(opts)[r.argmax(1)],k)
def decision(q,m,p,xlast,c,rho,fixed,sel,pr,th=None):
 # Only p_m, last observed token, prompt context and training-side prices.
 a=max(q.low,m);l=slice(a-1,q.cap)
 val=1+p.cumsum(1)-rho[:,None]*c
 if q.cost in ('C7','C8','C9'):val-=rho[:,None]*np.where(sel[:,None],pr[g8]['delta'][m,1:],pr[g32]['delta'][m,1:])
 k=val[:,l].argmax(1)+a
 if q.cost=='C0':k=np.clip(fixed,a,q.cap)
 if q.cost in ('C1','C2'):
  ok=xlast[:,0]>=th if q.cost=='C1' else xlast[:,4]<=th
  k=np.where(ok,q.cap,a)
 if q.cost in ('C3','C4'):k=(p>=(.5 if q.cost=='C3' else th)).sum(1).clip(a,q.cap)
 if not q.heads():
  nxt=next((j for j in q.schedule() if j>m),q.cap)
  if q.mode=='S10':return np.where(k==m,m,-1),None,None
  return np.where(k<=nxt,k,m-nxt),None,None
 opts=[step for step in q.steps if m+step<q.cap]
 if not opts:
  return np.where(k==q.cap,-1,k) if not q.lock else k,None,None
 if not q.lock:k=np.full(len(k),m)
 v=pick(val,k)
 top=np.partition(val[:,l],-2,axis=1)[:,-2:];gap=top[:,1]-top[:,0]
 h=-(xlogy(p,p)+xlogy(1-p,1-p)).mean(1)
 x=np.c_[p,p*p,v,h,gap,p[:,m-1:m+1]*(1-p[:,m-1:m+1])]
 if q.mode in ('S11','S12'):x=h if q.mode=='S11' else gap
 return k,x,v
def groupids(keys):
 order=sorted(set(keys),key=lambda k:sha256(('net-holdout:'+k).encode()).digest())
 lookup={k:j%4 for j,k in enumerate(order)}
 return np.array([lookup[k] for k in keys])
def policy(q,pr,i,p,params,training=False,j=-1,th=None):
 c,rho,fixed,sel=data_price(q,pr,i)
 a=np.zeros((len(i),16),np.int8);util={}
 if training:
  t=clock(j)[i];n=Y[i];grp=groupids(K[i])
 for m in reversed(q.schedule()):
  k,x,v=decision(q,m,p[:,m-1].astype(float),X[i,m-1],c,rho,fixed,sel,pr,th)
  opts=[step for step in q.steps if m+step<q.cap]
  if training:
   idx=np.where(k<0,m-k,k)
   base=pick(n,idx)-rho*(pick(t,idx)+delta(pr,sel,m,idx))
   if x is not None:
    pay=np.stack([util[m+step]-rho*(delta(pr,sel,m,m+step)+fee(q,pr,sel,step)) for step in opts],1)
    net=pay-base[:,None];params[m]=learn(q,x,pay,net,grp)
    act=np.empty_like(k)
    for f in range(4):
     ix=grp==f
     mod=learn(q,x[~ix],pay[~ix],net[~ix],grp[~ix])
     act[ix]=choose(q,mod,x[ix],opts,v[ix],k[ix])
    k=act
    for d,step in enumerate(opts):base=np.where(k==-step,pay[:,d],base)
   util[m]=base
  elif x is not None:k=choose(q,params[m],x,opts,v,k)
  a[:,m]=k
 return a
def ledger(q,pr,i,a,j=-1):
 # Ledger indexed by last observed depth; terminal fill incurs no extra check.
 sel=G[i]==g8;M=len(i);cur=np.full(M,q.schedule()[0]);k=np.zeros(M,int)
 path0=np.zeros((M,16),'b');ctrl=fee(q,pr,sel,cur);seg=np.zeros(M)
 for m in range(1,q.cap):
  use=(cur==m)&(k==0);act=a[:,m].astype(int);path0[use,m]=act[use]
  end=np.where(act>0,act,m-act)
  assert np.all((act[use]!=0)&(end[use]>=m)&(end[use]<=q.cap))
  seg[use]+=delta(pr,sel,m,end)[use]
  done=use&((act>0)|(end==q.cap));k[done]=end[done]
  nxt=use&~done;cur[nxt]=end[nxt]
  ctrl[nxt]+=fee(q,pr,sel,np.maximum(0,-act))[nxt]
 assert np.all((k>=q.low)&(k<=q.cap))
 return dict(i=i,k=k,path=path0,ctrl=ctrl,seg=seg,n=pick(Y[i],k),t=pick((T if j<0 else H[:,:,j])[i],k)+ctrl+seg)
def fullfit(q,g,b,j):
 pr=choose_price(g,b,j);par={};th=None
 if q.cost in ('C1','C2','C4'):
  opts={'C1':np.arange(.50,.951,.055),'C2':np.geomspace(.04,2.4,9),'C4':np.arange(.1,.91,.1)}[q.cost]
  i=I(g,b);p=cross(q.feat,b,g,q.groupfit)
  def score(h):
   tune=replace(q,mode="S3") if q.heads() else q; r=ledger(tune,pr,i,policy(tune,pr,i,p,{},th=h))
   return rate(r['n'],pick(clock(j)[i],r['k'])+r['ctrl']+r['seg'])
  th=max(opts,key=score)
 if q.heads():policy(q,pr,I(g,b),cross(q.feat,b,g,q.groupfit),par,True,j,th)
 return dict(q=q,pr=pr,params=par,th=th,g=g,b=b,j=j)
def fit(q,g,b,j):
 name=u/'models'/f'{q.id()}_{g}_{b}_{j}.pkl'
 if not q.heads() and q.cost not in ('C1','C2','C4'):return fullfit(q,g,b,j)
 if name.exists():
  with name.open('rb') as f:return pickle.load(f)
 obj=fullfit(q,g,b,j)
 tmp=name.with_suffix(f'.{os.getpid()}.tmp')
 with tmp.open('wb') as f:pickle.dump(obj,f)
 tmp.replace(name)
 return obj
def evaluate(obj,i,pricing=None):
 q,pr,par,th,g,b,j=[obj[t] for t in ['q','pr','params','th','g','b','j']]
 assert not set(ID[i])&set(ID[I(g,b)])
 p=pred(q.feat,b,g if q.groupfit else 'all')[i]
 a=policy(q,pr,i,p,par,th=th)
 return ledger(q,pricing or pr,i,a,j)
def combine(rows):
 d={k:np.concatenate([r[k] for r in rows]) for k in rows[0]};order=np.argsort(d['i'])
 assert len(set(d['i']))==len(order)
 return {k:v[order] for k,v in d.items()}
def oof(q,b=15,j=-1):
 file=u/'paths'/f'{q.id()}_{b}_{j}.npz'
 if file.exists():
  with np.load(file) as a:return {k:a[k] for k in a}
 r=combine([evaluate(fit(q,g,b^(1<<f),j),I(g,1<<f)) for g in GG for f in range(4) if b>>f&1])
 np.savez_compressed(file,**r)
 return r
