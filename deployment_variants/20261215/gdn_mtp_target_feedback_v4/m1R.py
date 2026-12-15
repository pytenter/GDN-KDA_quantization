import numpy as np
from pathlib import Path
from scan_analysis import oracle,csvout
from plan import write
from prepare import file_hash
m=[];summary=[]
with np.load('v3/analysis/dev.npz') as z:
 for g in ('speed8','speed32'):
    a=z['group']==g;n,t=z['n'][a],z['t'][a];i=np.arange(len(n));r=n.sum(0)/t.sum(0);j=r.argmax();k,b=oracle(n,t);L=(n[:,-1]-1).astype(int);h=k>=7
    assert np.all(k+1==np.maximum(1,L))
    g0=n[i,k]-n[:,j]-r[j]*(t[i,k]-t[:,j])
    g1=n[i,k]-n[:,j]-b*(t[i,k]-t[:,j])
    q=i,np.minimum(14,L)
    for dep in list(range(1,16))+['8+','12+']:
        u=(k+1==dep) if type(dep)==int else (k+1>=int(dep[:-1]))
        m.append(dict(length=g,k=dep,count=int(u.sum()),share_pct=100*u.mean(),contribution_pct=100*g0[u].sum()/g0.sum(),rho_oracle_pct=100*g1[u].sum()/g1.sum()))
    summary.append(dict(length=g,n=len(n),best_fixed=j+1,fixed_tps=r[j],oracle_tps=b,stop_after_first_bad=n[q].sum()/t[q].sum(),long_pct=100*h.mean(),contribution_pct=100*g0[h].sum()/g0.sum(),mismatch=0))
print(summary)
csvout(Path("analysis/M1.csv"),m);csvout(Path("analysis/M1-reference.csv"),summary)
write(Path('checks/M1.json'),dict(input=file_hash(Path('v3/analysis/dev.npz')),strict=2852,price='best fixed on same group',extra_cost=0))

