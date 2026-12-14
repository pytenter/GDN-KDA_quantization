"""Terminal, interval and confidence controllers for any legal horizon."""
import numpy as np
from utility_models import terminal,stats

def act(method,data,cfg):
    n,M=data['n'].shape
    x,p=data['x'],data['p'];ii=np.arange(n)
    fee=np.asarray(cfg['fee']);rho=cfg['rho']
    cost=np.broadcast_to(np.asarray(cfg['price']['mean']),(n,M))
    path=np.zeros((n,M),int)
    def finish(k,charge):
        return dict(path=path,k=np.broadcast_to(k,(n,)).copy(),charge=np.broadcast_to(charge,(n,)).copy())
    if method.startswith('fixed'):
        return finish(int(method[5:]),0.)
    if method=='hibana':
        q=data['q']
        gains=1+np.cumsum(q[:,None]**np.arange(1,M+1),axis=1)
        k=3+np.argmax(gains[:,2:]/(1+cfg['hibana_slope']*np.arange(2,M)),axis=1)
        path[:,0]=k
        return finish(k,0.)
    k=np.zeros(n,int);charge=np.full(n,float(cfg.get('split',0)))
    m0=1
    if method.startswith('once'):m0=int(method.split('-')[1])
    if method.startswith('period'):m0=int(method.split('-')[1])
    if method in ('confidence','svip-opt','dloop','dloop-full'):m0=3
    next_m=np.full(n,m0,int);prev=np.zeros(n,int)
    for m in range(1,M):
        take=(next_m==m)&(k==0)
        if not np.any(take):continue
        j=ii[take];a=m-prev[j]
        charge[j]+=fee[a]
        if method in ('svip-opt','confidence'):
            stop=x[j,m-1,4]>cfg['svip_h']**2 if method=='svip-opt' else x[j,m-1,0]<cfg['threshold']
            dec=np.where(stop,m,-1)
        elif method in ('dloop','dloop-full'):
            stop=x[j,m-3:m,6].sum(1)<cfg['dloop' if method=='dloop' else 'full_gate']
            z=m+3
            dec=np.where(stop,m,z if method=='dloop' or z+3>M else -3)
        elif method=='uncertain':
            lo,hi=cfg['uncertain_thresholds']
            c=np.minimum.accumulate(p[m][j],axis=1)[:,m]
            dec=np.where(c<lo,max(m,3),np.where(c>=hi,-4,-1))
        elif method=='myopic':
            score=p[m][j,m]-rho*(cost[j,m]-cost[j,m-1]+fee[1])
            dec=np.where((m>=3)&(score<=0),m,-1)
        elif method.startswith('once'):
            dec=terminal(p[m][j],cost[j],m,rho if method.endswith('utility') else None)[0]
        elif method.startswith('period'):
            goal=terminal(p[m][j],cost[j],m,rho if method.endswith('utility') else None)[0]
            dec=np.where(goal==m,m,-m0)
        else:raise ValueError(method)
        dec=np.where((dec<0)&(m-dec>=M),M,dec)
        path[j,m]=dec
        prev[j]=m
        k[j]=np.where(dec>0,dec,0)
        next_m[j]=m-dec
    assert np.all((k>=3)&(k<=M))
    return finish(k,charge)

def tune(data,cfg):
    x=data['x'];M=x.shape[1];q=np.linspace(0,1,45)
    slope,base=np.polyfit(np.arange(2,M),cfg['price']['mean'][2:],1)
    cfg['hibana_slope']=max(0.,float(slope/max(.001,base)))
    def choose(a,method,name):
        vals=[]
        for v in a:
            cfg[name]=v
            vals.append(stats(act(method,data,cfg),data)['tok_s'])
        cfg[name]=a[int(np.argmax(vals))]
    choose(np.unique(np.r_[0.,np.sqrt(np.maximum(0,np.quantile(x[:,2:M-1,4],q))),30.]).tolist(),'svip-opt','svip_h')
    choose(np.unique(np.r_[0.,np.quantile(x[:,2:M-1,0],q),1.]).tolist(),'confidence','threshold')
    for me,key in (('dloop','dloop'),('dloop-full','full_gate')):
        conf=np.concatenate([x[:,j:j+3,6].sum(1) for j in range(0,(6 if me=='dloop' else M)-3,3)])
        choose(np.unique(np.r_[-100.,np.quantile(conf,q),1.]).tolist(),me,key)
    choose([[.2,.72],[.28,.75],[.35,.82],[.42,.88],[.49,.92],[.28,.85],[.35,.65]],'uncertain','uncertain_thresholds')
    return cfg
