"""Stratified, paired prompt bootstrap with within-prompt repetitions preserved."""
import numpy as np
from collections import defaultdict
from shared import *
from learn import observations
import sys
BANDS=('8K','32K')
class Boot:
 def __init__(self,meta,band):
  self.keys=sorted([q['key'] for q in meta if q['group'][5:]+'K'==band],key=lambda k:(next(x['entropy'] for x in meta if x['key']==k),k))
  assert len(self.keys)==16
  rng=np.random.default_rng(321219)
  self.c=np.zeros((10000,16))
  for i in (0,8):
   j=rng.integers(i,i+8,(10000,8))
   np.add.at(self.c,(np.arange(10000)[:,None],j),1)
 def indexes(self,rows):return np.asarray([self.keys.index(r['key']) for r in rows])
 def sum(self,ix,value):return self.c@np.bincount(ix,weights=value,minlength=16)
 def dist(self,ix,N,T):
  n,t=self.sum(ix,N),self.sum(ix,T)
  return np.divide(n,t,out=np.full_like(t,np.nan),where=t>0)
 def auc(self,ix,y,p):
  # Number of positive-negative wins per pair of prompts, ties at half credit.
  M=np.zeros((16,16));pos=[];neg=[]
  for j in range(16):
   pos.append(p[(ix==j)&(y==1)]);neg.append(np.sort(p[(ix==j)&(y==0)]))
  for a,arr in enumerate(pos):
   for b,ref in enumerate(neg):
    M[a,b]=(np.searchsorted(ref,arr,'right')+np.searchsorted(ref,arr,'left')).sum()/2
  denom=np.outer(list(map(len,pos)),list(map(len,neg)))
  return M.sum()/denom.sum(),((self.c@M)*self.c).sum(1)/((self.c@denom)*self.c).sum(1)
def ci(x):return np.nanquantile(x,[.025,.975])
def metric(y,p):
 order=np.argsort(-p,kind='stable');last=np.flatnonzero(np.r_[np.diff(p[order])!=0,True])
 true=np.cumsum(y[order])[last]
 ap=np.sum(np.diff(np.r_[0,true])*true/(last+1))/sum(y)
 prob=np.clip(p,1e-12,1-1e-12)
 bins=[];ece=0
 for j in range(10):
  ix=(np.minimum((p*10).astype(int),9)==j)
  if not ix.any():continue
  err=(p[ix]-y[ix]).mean()
  bins.append(dict(bin=j,n=int(ix.sum()),confidence=p[ix].mean(),rate=y[ix].mean(),gap=err))
  ece+=abs(err)*ix.mean()
 return dict(AP=ap,BCE=-np.mean(y*np.log(prob)+(1-y)*np.log1p(-prob)),Brier=np.mean((p-y)**2),ECE=ece,actual=y.mean(),mean_prob=p.mean()),bins
def evaluate(d):
 meta=rows(d/'inputs.csv');q=read(d/'short.json')
 a=list(stream(d/'trajectory.jsonl.gz'));pred=list(stream(d/'probabilities.jsonl.gz'))
 assert len(a)==len(pred) and all(r['prefix_sha']==v['prefix_sha'] for r,v in zip(a,pred))
 calibration=[];streak=[];marg=[];grades=[];sizes=[];freq=[]
 for b in BANDS:
  boot=Boot(meta,b)
  pts=[r for r in pred if r['band']==b and not r['terminal']]
  obs=[r for r in a if r['band']==b and not r['terminal']]
  ix=boot.indexes(pts)
  for status in ('all','nonterminal','terminal'):
   subset=[r for r in a if r['band']==b and (status=='all' or r['terminal']==(status=='terminal'))]
   f=dict(band=b,sample=status,n=len(subset),prompts=len({r['key'] for r in subset}),clip=sum(x['clip'] for x in subset))
   for i in range(4):
    n=sum(x['L']==i for x in subset);f['L'+str(i)]=n;f['L'+str(i)+'_pct']=100*n/len(subset)
   freq.append(f)
  for m in (1,2):
   y=np.asarray([float(r['L']>=m+1) for r in pts]);cache={}
   keys=[g+'_'+str(m) for g in groups(m)]
   if m==2:keys+=['F0_early','F2_early','F3_early']
   for key in keys:
    g=key.split('_')[0];model='F0_1' if key=='F1_1' else key
    p=np.array([r[key] for r in pts])
    stats,cal=metric(y,p)
    auc,dist=boot.auc(ix,y,p)
    cache[key]=(stats,auc,dist)
    ident=dict(band=b,task='q'+str(m+1),group=key,model=model)
    calibration.extend(dict(**ident,**c) for c in cal)
    train=[q[str(t)]['models'][model]['n'] for t in range(4)]
    for t,n in enumerate(train):
     sizes.append(dict(**ident,fold=t,train=n,train_band=sum(r['fold']!=t for r in pts),test=sum(r['fold']==t for r in pts)))
    simple=cache[keys[0]]
    l,h=ci(dist);dl,dh=ci(dist-simple[2])
    grades.append(dict(**ident,train_min=min(train),train_max=max(train),test=len(y),positive=int(y.sum()),AUC=auc,lo=l,hi=h,**stats,dAUC=auc-simple[1],dlo=dl,dhi=dh,dBrier=stats['Brier']-simple[0]['Brier']))
   for u,v in [('F1','F0'),('F2','F1'),('F3','F2'),('H','F2'),('M','F2'),('G','F2')]+([('F0','F0_early'),('F2','F2_early'),('F3','F3_early')] if m==2 else []):
    l=cache[u+'_'+str(m)];r=cache[v if '_' in v else v+'_'+str(m)]
    lo,hi=ci(l[2]-r[2])
    marg.append(dict(band=b,task='q'+str(m+1),change=u+'-'+v,dAUC=l[1]-r[1],lo=lo,hi=hi,dAP=l[0]['AP']-r[0]['AP'],dBrier=l[0]['Brier']-r[0]['Brier'],dBCE=l[0]['BCE']-r[0]['BCE']))
  mask=np.array([r['count']==8 for r in obs]);good=np.array([bool(r['streak8']) for r in obs]);other=mask&~good
  p=boot.dist(ix,y*good,good)-boot.dist(ix,y*other,other)
  lo,hi=ci(p)
  streak.append(dict(band=b,streak_n=good.sum(),others_n=other.sum(),p3_streak=y[good].mean(),p3_other=y[other].mean(),delta=y[good].mean()-y[other].mean(),lo=lo,hi=hi))
 for name,v in [('labels',freq),('calibration',calibration),('increments',marg),('grade',grades),('streak',streak),('fold_counts',sizes)]:write(d/(name+'.csv'),v)
if __name__=='__main__':evaluate(Path(sys.argv[1]))
