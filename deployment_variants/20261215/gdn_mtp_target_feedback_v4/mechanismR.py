"""M2 and M3. Cluster resampling unit is the entire original prompt."""
import numpy as np,pandas as pd
from jointR import panel_folds
from prepare import *
from scan_analysis import csvout
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import sys
out=Path('analysis')
rng=np.random.default_rng(446)
def boot(key,X):
    # Clustered ratio of summed outcomes to summed observations, with missing denominators.
    sub,ix=np.unique(key,return_inverse=True)
    num=np.zeros((len(sub),X.shape[1]));den=np.zeros_like(num)
    np.add.at(num,ix,np.nan_to_num(X));np.add.at(den,ix,np.isfinite(X))
    w=rng.multinomial(len(sub),np.ones(len(sub))/len(sub),size=10000)
    a,b=w@num,w@den
    return np.nanpercentile(np.divide(a,b,out=np.full_like(a,np.nan),where=b>0),[2.5,97.5],axis=0)
def corr(key,x,y):
    if len(x)<4 or len(set(key))<2 or np.std(x)==0 or np.std(y)==0:return [None]*3
    _,i=np.unique(key,return_inverse=True)
    arr=np.stack([np.bincount(i,weights=w) for w in (x,y,x*x,y*y,x*y,np.ones(len(x)))],1)
    def c(Z):
        a,b,d,e,f,n=Z.T
        return (n*f-a*b)/np.sqrt(np.maximum(1.e-18,(n*d-a*a)*(n*e-b*b)))
    w=rng.multinomial(len(arr),np.full(len(arr),1/len(arr)),size=10000)
    return [c(arr.sum(0)),*np.percentile(c(w@arr),[2.5,97.5])]
def residual(X,Y,fold):
    r=np.zeros_like(Y,dtype=float)
    for f in np.unique(fold):
        tr=fold!=f
        model=make_pipeline(StandardScaler(),Ridge(alpha=20.))
        model.fit(X[tr],Y[tr]);r[~tr]=Y[~tr]-model.predict(X[~tr]).reshape(Y[~tr].shape)
    return r
def m2(title,d):
    band=[0,.5,.7,.9,.95,.99,1.00001];fold=panel_folds(d)
    h=d['H'][:,48+23]
    j=np.arange(len(h))
    # Once an incorrect draft exists the next match isn't an independent legal trial.
    i,u=np.where((d['r'][:,None]>0)&(d['L'][:,None]>=np.arange(14)))
    x=d['X'][i,u];p=x[:,0];key=d['key'][i];L=d['L'][i];g=d['group'][i];v=h[i];m=u+1
    X=np.c_[x,x**2,d['F'][i,u,7:],m,m*m,np.log1p(d['pos'][i]),d['pos'][i],d['ctx'][i],pd.get_dummies(d['task'][i]).to_numpy(float)]
    Ltimed=(d['rawN']-np.where(d['group']=='speed8',124.859,121.348)[:,None]*d['rawT']).argmax(1)+1
    Y=np.column_stack([L>=m,*[L>=a for a in [5,8,12,15]],L]).astype(float)
    adj=residual(X,Y,fold[i])+Y.mean(0)
    fields=['hit','ge5','ge8','ge12','ge15','capped_L']
    D=np.column_stack([Y,np.where(L>=m,(L>=m+1).astype(float),np.nan),np.where(d['timed'][i],Ltimed[i],np.nan),adj])
    names=fields+['next_if_alive','utility_opt_timed']+['adj_'+k for k in fields]
    rows=[];thresholds=[]
    label=np.zeros(len(i),int)
    for group in DATASETS:
        for f in range(4):
            include=(d['r']>0)&(fold!=f)&(d['group']==group)
            lo,hi=np.quantile(h[include],[1/3,2/3])
            cut=(g==group)&(fold[i]==f);label[cut]=np.searchsorted([lo,hi],v[cut])
            thresholds.append(dict(group=group,fold=f,train_prompts=len(set(d['key'][include])),low=lo,high=hi))
        for mode in ['first','legal']:
            use=(g==group)&((m==1) if mode=='first' else True)
            for a,b in zip(band,band[1:]):
                for t,cls in enumerate(['low','middle','high']):
                    c=use&(a<=p)&(p<b)&(label==t)
                    attrs=dict(group=group,scope=mode,low=a,high=min(1,b),history=cls,n=c.sum(),prompts=len(set(key[c])))
                    if c.any():
                        vals=D[c];valid=np.isfinite(vals).any(0)
                        l,r=boot(key[c],vals[:,valid])
                        for name,mu,L1,R1 in zip(np.array(names)[valid],np.nanmean(vals[:,valid],0),l,r):
                            attrs.update({name:mu,name+'_lo':L1,name+'_hi':R1})
                        attrs.update(m=m[c].mean(),confidence=p[c].mean(),past=v[c].mean(),timed_rows=d['timed'][i][c].sum(),alive=(L[c]>=m[c]).sum())
                    rows.append(attrs)
    csvout(out/(title+'-M2.csv'),rows);csvout(out/(title+'-thresholds.csv'),thresholds)
    # Within-probability standardized association (residuals can fall outside [0,1]).
    rv=residual(X,v[:,None],fold[i])[:,0]
    ch=[]
    for group in DATASETS:
        for mode in ['first','legal']:
            take=(g==group)&((m==1) if mode=='first' else True)
            for idx,metric in enumerate(fields):
                r,l,b=corr(key[take],rv[take],adj[take,idx])
                ch.append(dict(group=group,scope=mode,target=metric,n=take.sum(),r=r,lo=l,hi=b))
    # Compare after adding right-censored acceptance statistics. Include a within-task-prompt diagnostic.
    cols=np.r_[0:5,48:53,96:101,144:149,192:197,240:242]
    Z=np.c_[X,d['H'][i][:,cols]]
    r3=residual(Z,np.column_stack((v,Y)),fold[i])
    for group in DATASETS:
        for mode in ['first','legal']:
            take=(g==group)&((m==1) if mode=='first' else True)
            for within in [False,True]:
                rr=r3[take].copy();ids=key[take]
                if within:
                    for kk in np.unique(ids):rr[ids==kk]-=rr[ids==kk].mean(0)
                for idx,metric in enumerate(fields):
                    r,l,b=corr(ids,rr[:,0],rr[:,idx+1])
                    ch.append(dict(group=group,scope=mode+('_within' if within else '_withF1'),target=metric,n=take.sum(),r=r,lo=l,hi=b))
    csvout(out/(title+'-M2-residual.csv'),ch)
    print([r for r in ch if r['target']=='capped_L'],flush=True)
def m3(title,d):
    ep=pd.read_csv(out/(title+'-episodes.csv.gz'))
    ep=ep.loc[ep.terminal==0].reset_index(drop=True)
    fold=ep.key.map(dict(zip(d['key'],panel_folds(d))))
    ep=ep.loc[fold.notna()].copy();fold=fold[fold.notna()].to_numpy()
    gp=ep.groupby('key',sort=False)
    # Previous window ends t-1. Lag 1 labels the next round (t). No candidate after first rejection.
    errors=(ep.accepted.values==0).astype(float)
    p=ep.first_p.values
    x=np.c_[p,p*p,np.log(1.000001-p),ep.before,np.log1p(ep.before),pd.get_dummies(ep.task).to_numpy(float),ep.group=='speed32']
    histories=np.stack([gp.abs_D.transform(lambda a:a.rolling(q,min_periods=1).mean()).values for q in (1,2,4,8,16)]+[gp.abs_D.transform(lambda a:a.ewm(alpha=.2,adjust=False).mean()).values],1)
    rows=[]
    for lag in range(1,9):
        prev=np.where(ep['round'].values>=lag)[0];old=prev-lag
        keys=ep.key.values[prev];assert (keys==ep.key.values[old]).all()
        Y=np.column_stack([errors[prev],histories[old]])
        R=residual(x[prev],Y,fold[prev])
        for g in DATASETS:
            for task in ['all',*sorted(set(ep.task))]:
                take=(ep.group.values[prev]==g)&((ep.task.values[prev]==task) if task!='all' else True)
                if not take.any():continue
                has=(p[prev]>=.95)&(p[old]>=.95)&take
                for j,history in enumerate(('1','2','4','8','16','EMA')):
                    raw=corr(keys[take],Y[take,j+1],Y[take,0])
                    adj=corr(keys[take],R[take,j+1],R[take,0])
                    a=has&(errors[old]==1);b=has&~a
                    rows.append(dict(group=g,task=task,window=history,lag=lag,n=int(take.sum()),questions=len(set(keys[take])),raw=raw[0],raw_lo=raw[1],raw_hi=raw[2],adjusted=adj[0],lo=adj[1],hi=adj[2],prev_high_bad=a.sum(),prev_high_good=b.sum(),again=errors[prev][a].mean() if a.any() else None,control=errors[prev][b].mean() if b.any() else None))
    csvout(out/(title+'-M3.csv'),rows)
    print([r for r in rows if r['task']=='all' and r['window']=='4' and r['lag']==1],flush=True)
if __name__=='__main__':
    t=sys.argv[1];d=dict(np.load(out/(t+'.npz')));m2(t,d);m3(t,d)
