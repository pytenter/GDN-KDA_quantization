"""Fold-local reliability. No target lookup on an evaluation or future row."""
from pathlib import Path
from prepare import *
from plan import write
from jointR import panel_folds
from scan_analysis import csvout
import numpy as np,pandas as pd,sys
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
edges=np.array([.5,.7,.9,.95,.99,.999],dtype=np.float32)
def counts(frame):
    z=np.searchsorted(edges,frame.p_d.to_numpy(dtype=np.float32),side='right')+(frame.position.values.astype(int)-1)*7
    return np.stack([np.bincount(z,weights=l,minlength=112).reshape(16,7) for l in (None,frame.match)]).astype(float)
def lookup(stat,smooth=True):
    n,h=stat
    # Shrink first within probability bins, then toward pooled match at this confidence.
    r=(h.sum(0)+1)/(n.sum(0)+2)
    return ((h+24*r)/(n+24) if smooth else np.divide(h,n,out=np.broadcast_to(r,n.shape).copy(),where=n>0)).astype('f')
def correct(bg,table,hist,j):
    # Recompute just the calibrated columns using the same update and lag mask as online.
    p=bg.p_d.to_numpy(dtype='f');i=bg.position.to_numpy(dtype=int)-1;y=bg.match.to_numpy(dtype='f')
    prior=table[i,np.searchsorted(edges,p,side='right')]
    r=y-prior
    z=[r,np.ones(len(i)),r*r,prior]
    for ok in (p>=.95,i<3,(i>=3)&(i<7),i>=7):z+=[r*ok,ok]
    ep=bg['round'].values
    zz=np.stack([np.bincount(ep,weights=a,minlength=max(ep.max()+1,j.max()+1)) for a in z],1).astype('f')
    ema=zz.copy()
    for t in range(1,len(zz)):ema[t]=.8*ema[t-1]+.2*zz[t]
    for q,w in enumerate([1,4,8,16,0]):
        if w:
            v=j[:,None]-1-np.arange(w)
            avg=(zz[v.clip(0)]*(v>=0)[:,:,None]).sum(1)/np.maximum(1,np.minimum(j,w))[:,None]
        else:avg=ema[(j-1).clip(0)]*(j[:,None]>0)
        a=avg[:,1].clip(.001);mu=avg[:,0]/a
        hist[:,48*q+36:48*q+48]=np.column_stack([mu,(avg[:,2]/a-mu**2).clip(0),avg[:,3]/a,avg[:,4::2]/(avg[:,5::2]+1),np.log1p(avg[:,5::2]),np.log1p(avg[:,1])])
def prepare(title):
    df=pd.read_csv(f'analysis/{title}-feedback.csv.gz')
    d=dict(np.load('analysis/'+title+'.npz'));fold=panel_folds(d)
    mapping=dict(zip(d['key'],fold));df=df.loc[df.key.isin(mapping)].copy()
    df['fold']=df.key.map(mapping)
    groups=dict(tuple(df.groupby('key')))
    cnt={k:counts(v) for k,v in groups.items()};report=[]
    y=df.match.values;pdraft=df.p_d.values.clip(1e-8,1-1e-8)
    X=np.column_stack([np.log(pdraft/(1-pdraft)),np.eye(15)[df.position.values-1]])
    gvals={k:np.zeros(len(df)) for k in ['raw','bin','logistic','isotonic','smoothed']}
    for held in range(5):
        inc=[k for k in cnt if mapping[k]!=held];c=sum(cnt[k] for k in inc)
        tab=lookup(c);hist=d['H'].copy()
        for k,bg in groups.items():
            ii=d['key']==k
            # Training examples see a table that also leaves out their own prompt.
            own=lookup(c-cnt[k]) if k in inc else tab
            a=hist[ii].copy();correct(bg,own,a,d['r'][ii]);hist[ii]=a
        np.savez_compressed('fit/'+title+'-history'+str(held)+'.npz',H=hist,table=tab)
        if held==4:
            write(Path('fit')/(title+'-table.json'),tab.tolist())
            break
        tr=df.fold.values!=held;mask=~tr
        pos=df.position.values[mask]-1;b=np.searchsorted(edges,pdraft[mask].astype('f'),side='right')
        gvals['raw'][mask]=pdraft[mask]
        gvals['bin'][mask]=lookup(c,False)[pos,b]
        gvals['smoothed'][mask]=tab[pos,b]
        gvals['logistic'][mask]=LogisticRegression(max_iter=150).fit(X[tr],y[tr]).predict_proba(X[mask])[:,1]
        for k in range(1,16):
            v=(df.position.values==k);i=tr&v;t=mask&v
            if t.any():gvals['isotonic'][t]=IsotonicRegression(out_of_bounds='clip').fit(pdraft[i],y[i]).predict(pdraft[t])
    df['local_mean']=0.;df['local_adjusted']=0.
    df['resid']=y-gvals['smoothed'];df['reliability']=gvals['smoothed']
    # At any supervised pair, local quantities are through the PREVIOUS round only.
    pg=df.groupby(['key','round'],sort=False).agg(n=('match','size'),acc=('match','sum'),err=('resid','sum'))
    pg=pg.groupby(level=0).cumsum()-pg
    ij=pd.MultiIndex.from_frame(df[['key','round']]);a=pg.loc[ij]
    gvals['local_rate']=(a.acc.to_numpy()+16*gvals['smoothed'])/(a.n.to_numpy()+16.)
    gvals['local_residual']=(gvals['smoothed']+a.err.to_numpy()/(a.n.to_numpy()+16)).clip(.0001,.9999)
    df['local_mean']=gvals['local_rate'];df['local_adjusted']=gvals['local_residual']
    for g in DATASETS:
        for band in range(7):
            i=(df.group.values==g)&(np.searchsorted(edges,pdraft.astype('f'),side='right')==band)
            for k,pr in gvals.items():
                if not i.any():continue
                report.append(dict(group=g,bin=band,low=float(np.r_[0,edges][band]),high=float(np.r_[edges,1][band]),predictor=k,items=int(i.sum()),questions=len(set(df.key[i])),confidence=pdraft[i].mean(),p_hat=pr[i].mean(),hit=y[i].mean(),error=pr[i].mean()-y[i].mean(),brier=((pr[i]-y[i])**2).mean(),nll=log_loss(y[i],pr[i].clip(1e-7,1-1e-7),labels=[0,1])))
    dest=Path('analysis')
    csvout(dest/(title+'-M4.csv'),report)
    df.to_csv(dest/(title+'-oof.csv.gz'),index=False)
    print(title,len(df),len(mapping),{k:round(np.mean((v-y)**2),6) for k,v in gvals.items()},flush=True)
if __name__=='__main__':prepare(sys.argv[1])

