"""Model inputs are built before labels. K is the locked depth, d a single terminal action."""
from events import *
from scipy.special import expit,logit,softmax
from scipy.optimize import minimize
from scipy.optimize import isotonic_regression
from itertools import combinations
import pickle
DS=np.array([1,2,4]);J=np.arange(1,16)
CAL=['raw','temperature','platt','isotonic','depth','separate']
def scale(x):
 mu=x.mean(0);sd=x.std(0).clip(.0001);return mu,sd
def std(x,params):
 return ((x-params[0])/params[1]).clip(-8,8)
def solve(f,n):
 return minimize(f,np.zeros(n),jac=True,method='L-BFGS-B',options={'maxiter':75,'ftol':1.e-10,'maxcor':6}).x
def calibration(p,y,typ):
 a=logit(p.clip(1e-6,1-1e-6))
 if typ=='isotonic':
  u,inv,c=np.unique(p.ravel(),return_inverse=True,return_counts=True)
  h=np.bincount(inv,y.ravel())/c
  return ('iso',u,isotonic_regression(h,weights=c.astype(float)).x)
 # Monotone Platt, temperature only, or shared slope and depth trend
 z=np.stack([a.ravel(),np.ones(a.size),np.tile((J-8)/7,len(a))],1)[:,:{'temperature':1,'platt':2,'depth':3}[typ]]
 def f(w):
  b=w.copy();b[0]+=1.;s=z@b;q=expit(s)
  return np.sum(np.logaddexp(0,s)-y.ravel()*s)+.5*w@w,z.T@(q-y.ravel())+w
 w=solve(f,z.shape[1]);w[0]=max(.001,1+w[0])
 return ('link',np.pad(w,(0,3-len(w))))
def calfit(a,typ):
 if typ=='raw':return {}
 if typ=='separate':
  return {s:calibration(a['p'][a['stage']==s],a['surv'][a['stage']==s],'platt') for s in (1,2)}
 return {0:calibration(a['p'],a['surv'],typ)}
def applycal(p,stage,par):
 out=p.copy()
 for key,rule in par.items():
  sel=(stage==key) if key else np.ones(len(p),bool);x=p[sel]
  if rule[0]=='iso':out[sel]=np.interp(x,rule[1],rule[2])
  else:
   a,b,c=rule[1];out[sel]=expit(a*logit(x.clip(1e-6,1-1e-6))+b+c*(J-8)/7)
 out=np.minimum.accumulate(out,axis=1)
 assert np.all(np.diff(out,axis=1)<=0) and np.min(out)>=0 and np.max(out)<=1
 return out
def expected(p,m):
 a=p.cumsum(1)
 return a[np.arange(len(m))[:,None],(m[:,None]+DS).clip(max=15)-1]-pick(a,m)[:,None]
def inputs(x,m,ctx,z,cost,dt,history):
 I=np.arange(len(m));s=classes(z);use=J<=m[:,None];tail=x[I,m-1].astype(float)
 # Remove inaccessible slots before reductions; recomputed from visible prefix only.
 x=np.where(use[:,:,None],x,0).astype(float);p=x[:,:,0];e=x[:,:,4];gap=x[:,:,2];mu=p.sum(1)/m
 f0=np.column_stack([m,tail[:,[0,1,2,4,6]]])
 count=((np.where(use,p,1)[:,::-1]>=.9).cumprod(1)).sum(1)-(15-m)
 f1=np.column_stack([f0,x[:,:,6].sum(1),np.where(use,p,1).min(1),mu,(p*p).sum(1)/m-mu**2,e.max(1),np.where(use,gap,1).min(1),tail[:,0]-p[I,(m-2).clip(min=0)],count])
 f2=np.column_stack([f1,z['p'],z['value'],z['gains'],z['lockgain'],z['actionstart'],m-z['actionstart'],s==2])
 f3=np.column_stack([f2,ctx,cost,dt])
 return [f0,f1,f2,f3,np.column_stack([f3,history[:,:6]]),np.column_stack([f3,history])]
def build(g,z,b,trainT,labelT):
 z=view(z,classes(z)<3)
 i=z['index'];m=z['actionk'];s=classes(z);end=m[:,None]+DS;legal=end<=15;end=end.clip(max=15)
 c,center,slope,rho=book(g,b,trainT)
 idx=np.arange(len(i))[:,None];de=splits[g][m[:,None],end]
 dt=c[end-1]-c[m-1,None]+de
 ctxT=c[None,:]+(ctx[i,None]-center)*slope/1e4
 dt5=ctxT[idx,end-1]-ctxT[idx,m[:,None]-1]+de
 dt=np.where(legal,dt,0);dt5=np.where(legal,dt5,0)
 feats=inputs(X[i],m,ctx[i],z,np.broadcast_to(c,(len(m),15)),dt,A['hist'][i])
 ans=dict(i=i,m=m,stage=s,p=z['p'].astype(float),legal=legal,dt=dt,dt5=dt5,rho=rho,proxy=proxy(g,z),fee=fees[g][1],feat=feats)
 # supervision/evaluation only
 y=pick(n[i],m);sec=pick(labelT[i],m)+z['actioncost'];dn=n[i[:,None],end-1]-y[:,None]
 actual=labelT[i[:,None],end-1]-labelT[i[:,None],m[:,None]-1]+de
 delta=dn-rho*actual
 ans.update(surv=(L[i,None]>=J).astype(float),wrong=(L[i]<m).astype(float),remaining=(L[i,None]>=m[:,None]+np.arange(1,5)).astype(float),y=y,seconds=sec,dn=dn,actual=actual,label=delta,base=z['actioncost'])
 return ans
def choose(scores,legal):
 return np.column_stack([np.zeros(len(scores)),np.where(legal,scores,-np.inf)]).argmax(1)
def take(q,act):return np.where(act==0,0,q[np.arange(len(q)),act-1])
def objective(a,act):
 return take(a['dn'],act),take(a['actual'],act)
def logpred(x,y,valid):
 def f(w):
  z=w.reshape(x.shape[1],-1);s=x@z;e=expit(s);reg=z.copy();reg[-1]=0
  return np.sum((np.logaddexp(0,s)-y*s)*valid)+2.5*np.sum(reg**2),(x.T@((e-y)*valid)+5*reg).ravel()
 return solve(f,x.shape[1]*y.shape[1]).reshape(x.shape[1],-1)
def ridge(x,y,ok):
 I=np.eye(x.shape[1])*20;I[-1,-1]=0
 return np.column_stack([np.linalg.solve(x[v].T@x[v]+I,x[v].T@col[v]) for col,v in zip(y.T,ok.T)])
def actionfit(x,y,valid,pairwise):
 # Relative to stop. Fit weighted conditional logit; calibrate scale on training only.
 U=np.column_stack([np.zeros(len(x)),y]);ok=np.column_stack([np.ones(len(x),bool),valid])
 top=np.where(ok,U,-np.inf).argmax(1)
 def f(w):
  w=w.reshape(x.shape[1],3);z=np.column_stack([np.zeros(len(x)),x@w]);loss=0;gr=np.zeros_like(z)
  if pairwise:
   for a,b in combinations(range(4),2):
    d=U[:,a]-U[:,b];v=z[:,a]-z[:,b];weight=abs(d)*ok[:,a]*ok[:,b]
    loss+=weight@(np.logaddexp(0,v)-(d>0)*v)
    e=weight*(expit(v)-(d>0));gr[:,a]+=e;gr[:,b]-=e
  else:
   v=softmax(np.where(ok,z,-np.inf),1);prob=v[np.arange(len(x)),top]
   # Compare to best legal utility (including stop).
   costs=np.where(ok,U[np.arange(len(x)),top,None]-U,0)
   weight=costs.sum(1)/valid.sum(1)
   loss=-weight@np.log(prob.clip(1e-30))
   gr=v;gr[np.arange(len(x)),top]-=1;gr*=weight[:,None]
  return loss+2.5*np.sum(w*w),(x.T@gr[:,1:]+5*w).ravel()
 w=solve(f,x.shape[1]*3).reshape(-1,3)
 u=(x@w)[valid];sc=max(.001,(u@y[valid])/(u@u+1e-12))
 return w*sc
def joint(x,a,weight):
 # shared two-dimensional linear bottleneck with weighted reduced-rank LS and auxiliary Brier label
 y=np.column_stack([a['label'],a['wrong']*np.sqrt(weight)]);valid=np.column_stack([a['legal'],np.ones(len(x),bool)])
 w=ridge(x,y,valid);A,_,_=np.linalg.svd(w,full_matrices=False);enc=A[:,:2]
 for j in range(9):
  emb=np.column_stack([x@enc,np.ones(len(x))]);out=ridge(emb,y,valid)
  mats=np.zeros((2*x.shape[1],)*2);rhs=np.zeros(len(mats))
  for c,v in enumerate(valid.T):
   F=np.column_stack([x[v]*out[h,c] for h in [0,1]])
   mats+=F.T@F;rhs+=F.T@(y[v,c]-out[-1,c])
  enc=np.linalg.solve(mats+np.eye(len(mats))*20,rhs).reshape(2,-1).T
 return enc,out
def mlp(x,y,valid,width,seed):
 import torch
 torch.manual_seed(seed)
 widths=[x.shape[1]-1]+width+[3]
 seq=[]
 for a,b in zip(widths,widths[1:]):
  if seq:seq.append(torch.nn.ReLU())
  seq.append(torch.nn.Linear(a,b))
 model=torch.nn.Sequential(*seq)
 opt=torch.optim.AdamW(model.parameters(),lr=.008,weight_decay=.03)
 xx,yy,ok=(torch.tensor(z,dtype=torch.float32) for z in (x[:,:-1],y,valid))
 for ep in range(65):
  opt.zero_grad(set_to_none=True)
  loss=((model(xx)-yy).square()*ok).sum()/ok.sum()
  loss.backward();opt.step()
 return [(v.weight.detach().numpy().T.copy(),v.bias.detach().numpy().copy()) for v in seq if isinstance(v,torch.nn.Linear)]
def fitmodel(a,method,f=2,weight=1.,arch=()):
 x=a['feat'][f];sc=scale(x);x=np.column_stack([std(x,sc),np.ones(len(x))]);valid=a['legal'];y=a['label']
 target=a['dn'] if method=='M4' else y
 if arch:w=mlp(x,target,valid,list(arch),446)
 elif method=='M2':
  w=logpred(x,a['wrong'][:,None],np.ones((len(x),1)))
 elif method=='M3':w=logpred(x,a['remaining'],a['m'][:,None]+np.arange(1,5)<=15)
 elif method=='M6':w=joint(x,a,weight)
 elif method in ['M7','M7c']:w=actionfit(x,y,valid,method=='M7')
 else:
  if method=='M5offset':target=y+a['rho']*a['dt']
  w=ridge(x,target,valid)
 return (sc,w,f,method,arch,weight)
def infer(a,model):
 sc,w,f,meth,arch,wt=model
 x=np.column_stack([std(a['feat'][f],sc),np.ones(len(a['m']))])
 if arch:
  o=x[:,:-1]
  for j,(wt,bias) in enumerate(w):o=(np.maximum(o,0) if j else o)@wt+bias
 elif meth=='M6':
  enc,out=w;o=np.column_stack([x@enc,np.ones(len(x))])@out
  return o[:,:3],(o[:,3]/np.sqrt(wt)).clip(0,1)
 else:o=x@w
 if meth=='M2':return expit(o[:,0])
 if meth=='M3':o=np.minimum.accumulate(expit(o),1).cumsum(1)[:,DS-1]
 if meth in ['M4','M3','M5offset']:o=o-a['rho']*a['dt']
 return o
def params(model):
 sc,w,f,meth,arch,wt=model
 if arch:return sum(x.size+y.size for x,y in w)
 return sum(t.size for t in w) if isinstance(w,tuple) else w.size
def risk_gain(train,test,risk):
 # Restricted risk-only proxy E[deltaN | not yet wrong, d legal] * survival of current chain
 v=train['legal']&(train['wrong'][:,None]==0)
 factors=(train['dn']*v).sum(0)/v.sum(0).clip(min=1)
 return (1-risk[:,None])*factors-test['rho']*test['dt'],factors
def actionrisk(r,thr,d,legal):
 return ((r<thr)&legal[:,d-1]).astype(int)*d
