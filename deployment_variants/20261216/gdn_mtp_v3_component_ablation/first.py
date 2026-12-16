from base import *
from functools import lru_cache
import pickle
FEATS='F0 F1a F1b F1 F2 F12 F14 F124 H1'.split()
cal=np.load(inp/'cal.npz')
@lru_cache(None)
def book(b):
 a=[]
 for g in GG:
  sel=np.isin(cal['key'],K[I(g,b)]);assert sel.any()
  v=cal['v'][sel].mean(0)
  f=np.median([r['host_s'] for r in read(inp/f'prev-{g}.json')['checks'] if r['method']=='utility'])
  a.append(np.r_[v,1e3*f])
 slope=(a[1]-a[0])/2.4
 return np.array([a[0]-.9*slope,slope],dtype=np.float32)
def features(s,c,code,cb=None):
 m=s.shape[1];p=s[:,:,0];e=s[:,:,4];v=s[:,:,3].clip(0,40);d=s[:,:,2];lp=s[:,:,6].clip(-30,0)
 if code=='F0':return p[:,-1:]
 if code=='F1a':return np.c_[p[:,-1],e[:,-1],v[:,-1],d[:,-1]]
 if code=='F1b':return p
 if code=='H1':
  p=p.astype(float)
  return np.c_[p[:,0]*0+m,s[:,-1,[0,1,2,4,6]],s[:,:,6].astype(float).sum(1),p.min(1),p.mean(1),p.var(1),e.max(1),d.min(1),p[:,-1]-p[:,max(0,m-2)],(p[:,::-1]>=.9).cumprod(1).sum(1),s[:,-1,3],c].astype('f')
 a=[]
 if '1' in code:a.extend([p,e,v,lp,d])
 if '2' in code:a.extend([lp.sum(1),p.min(1),p.mean(1),e.max(1),e.mean(1),v.min(1),p[:,-1]-(p[:,:-1].mean(1) if m>1 else p[:,0]),p.var(1),(p[:,::-1]>.9).cumprod(1).sum(1),p[:,0]*0+m])
 if '4' in code:
  c=c.astype('f')/1e4;a.append(c)
  if '2' not in code:a.append(c*0+m)
  a.append(cb[0]+c[:,None]*cb[1])
 return np.column_stack(a).astype('f')
def dim(code,m):return features(X[:2,:m],ctx[:2],code,book(15)).shape[1]
def path(code,b,g):return u/'models'/f'first_{code}_{b}_{g}.pkl'
def train(code,b,g):
 import torch,ast,dataclasses
 if path(code,b,g).exists():return
 torch.set_num_threads(1)
 ns=dict(torch=torch,np=np,dataclass=dataclasses.dataclass)
 tree=ast.parse((inp/'fit_early.py').read_text())
 tree.body=[d for d in tree.body if getattr(d,'name','') in ('fit','standard','Linear')]
 exec(compile(tree,'legacy_logistic','exec'),ns)
 ix=I(g,b);a=[];models={};cb=book(b) if '4' in code else None
 for m in range(1,15):
  x=features(X[:,:m],ctx,code,cb)
  xx=X.copy();xx[:,m:]=np.nan
  assert np.array_equal(features(xx[:,:m],ctx,code,cb),x)
  model=ns['fit'](x[ix],truth[ix].astype('f'),446)
  models[m]=model.serialize()
  a.append(np.minimum.accumulate(model.predict(x),1))
 r=np.stack(a,1).astype('f');assert np.isfinite(r).all() and (np.diff(r,axis=2)<=0).all()
 np.save(u/'oof'/(path(code,b,g).stem+'.npy'),r)
 with path(code,b,g).open('wb') as f:pickle.dump(dict(book=cb,heads=models,group=g,code=code,mask=b),f)
@lru_cache(56)
def pred(code,b,g='all'):
 if not path(code,b,g).exists():train(code,b,g)
 return np.load(u/'oof'/(path(code,b,g).stem+'.npy'),mmap_mode='r')
if __name__=='__main__':
 for code in ['F12','F1','F2','F0','H1','F1b','F1a','F14','F124']:
  for b in [14,13,11,7,15,3,5,6,9,10,12,1,2,4,8]:train(code,b,'all')
  print('done',code,flush=True)
