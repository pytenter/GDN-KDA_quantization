from predict3 import *
from utility_models import folds
from collections import defaultdict
from scan_analysis import oracle
def metrics(ds,p,price,mask,method,fold,g):
    x=p[mask]
    y=ds['y'][mask][:,None,:]
    out=[]
    n,t=ds['n'][mask],ds['t'][mask]
    rho=(price['rho'])
    perf=n-rho*t
    for i in range(14):
        m=i+1; v=x[:,i].clip(1e-6,1-1e-6)
        pred=1+v.cumsum(1)
        k=i+(pred-rho*np.asarray(price['cost']))[:,i:].argmax(1)
        idx=np.arange(len(k));opt=i+perf[:,i:].argmax(1)
        Y=y[:,0,:].astype(float)
        ece=np.abs(np.bincount((10*v).astype(int).ravel(),(v-Y).ravel())).sum()/v.size
        out.append(dict(group=g,fold=fold,method=method,m=m,prefixes=len(k),bce=-(Y*np.log(v)+(1-Y)*np.log1p(-v)).mean(),brier=((Y-v)**2).mean(),ece=ece,mae=np.abs(Y.sum(1)-v.sum(1)).mean(),depth_mae=np.abs(k-opt).mean(),loss=np.mean(perf[idx,opt]-perf[idx,k]),tokens=n[idx,k].sum(),seconds=t[idx,k].sum()+len(k)*price['fee'][m]))
    return out
def prices(ds,g,tr):
    n,t=ds['n'][tr],ds['t'][tr]
    name=Path('results/cost1/costs')/(g+'.json')
    from graph_costs import prices as read_prices
    book=read_prices(read(name))
    return dict(rho=float((n.sum(0)/t.sum(0)).max()),cost=t.mean(0).tolist(),fee=book['fees'],delta=book['delta'])
def main():
    ds=data();fold=folds(ds['key'])
    rows=[];allrows=[];sel={}
    for a,b in CANDIDATES:
        method=a+'-'+b
        for f in range(4):
            with np.load('fit/'+method+f'/o{f}.npz') as file:prob=file['p']
            for g in GROUPS:
                keep=ds['group']==g;book=prices(ds,g,keep&(fold!=f))
                allrows+=metrics(ds,prob,book,keep&(fold==f),method,f,g)
        for g in GROUPS:
            values=[r for r in allrows if r['group']==g and r['method']==method]
            avg={k:np.average([r[k] for r in values],weights=[r['prefixes'] for r in values]) for k in ('bce','brier','ece','mae','depth_mae','loss')}
            rate=lambda pos:sum(r['tokens'] for r in values if r['m'] in pos)/sum(r['seconds'] for r in values if r['m'] in pos)
            rows.append(dict(group=g,method=method,**avg,lock1=rate([1]),first3=rate([1,2,3]),all=rate(range(1,15))))
    for g in GROUPS:
        items=[r for r in rows if r['group']==g]
        order=sorted(items,key=lambda r:r['first3'],reverse=True)
        sel[g]=list(dict.fromkeys([order[0]['method'],next(r['method'] for r in order if r['method'].startswith('hazard')),order[1]['method']]))
    csvout(Path('analysis/predictors.csv'),rows);csvout(Path('analysis/predictors-by-m.csv'),allrows)
    write(Path('fit/selection1.json'),sel)
    print(sel)
if __name__=='__main__':main()
