"""Precommitted sensitivity audit of the old cost prior, with no access to test outputs."""
import json,hashlib
from pathlib import Path
import pandas as pd
import numpy as np
def load(p):return json.loads(Path(p).read_text())
root=Path('report/selection')
a=load('../checks/price4.json')['fee']
b=load('checks/priceS.json')['fee']
assert load('checks/cost-price-before-test.json')['formal']==0
f=pd.read_csv('analysis/fastprice-components.csv')
assert abs(b-f.loc[f.name=='native_decision','wall_us'].median()/1e6)<1e-12
def cost(dir):
    ctl=load(dir+'fit/devS.json')
    return {v['book']['fee'] for g in ctl['joint'].values() for v in g.values()}
assert cost('../')=={a} and cost('')=={b}
d=np.load('analysis/selection.npz')
u=np.load('../fit/selection/eval.npz')
v=np.load('fit/selection/eval.npz')
for k in ['N','rate','prefix','key','fold']:assert np.array_equal(u[k],v[k])
for k in ['T','TM']:assert np.allclose(v[k]-u[k],(b-a)*np.minimum(np.arange(1,16),14)[None,:],rtol=0,atol=1e-10)
def pick(p,ev):
    s=p[:,:,1:][:,:,::-1].cumsum(2)[:,:,::-1].cumsum(2)
    tail=s-ev['rate'][:,None,:]*ev['T'][:,None,:]
    m=np.arange(14)
    cont=np.where(np.arange(15)>m[:,None],tail,-np.inf).max(2)>tail[:,m,m]
    return 1+np.c_[~cont,np.ones(len(p),bool)].argmax(1)
rows=[]
for name in load('fit/selection/shortlist.json')['methods'].values():
    old=np.load('../fit/selection/'+name+'.npz')['p'];new=np.load('fit/selection/'+name+'.npz')['p']
    if 'regret' not in name:assert np.array_equal(old,new)
    x=pick(old,u);y=pick(old,v);z=pick(new,v)
    for g in ['speed8','speed32']:
        ix=(d['group']==g)&d['timed']
        def score(k):
            j=np.flatnonzero(ix),k[ix]-1
            return u['N'][j].sum()/v['TM'][j].sum()
        rows.append(dict(group=g,model=name,timed=int(ix.sum()),before_us=a*1e6,after_us=b*1e6,k_old=x[ix].mean(),k_changed_price=y[ix].mean(),k_refit=z[ix].mean(),price_only_changed=(x[ix]!=y[ix]).sum(),refit_changed=(y[ix]!=z[ix]).sum(),same_p=bool(np.array_equal(old,new))))
pd.DataFrame(rows).to_csv(root/'price-correction.csv',index=False)
print(pd.DataFrame(rows)[['group','model','timed','price_only_changed','refit_changed']].to_string(index=False))

