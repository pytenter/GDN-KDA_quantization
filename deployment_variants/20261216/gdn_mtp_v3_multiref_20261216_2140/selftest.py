"""In-memory statistical unit tests. No model, no writing into measured tables."""
from panel_stats import *
import panel_stats, allocation
def test():
 captured={}
 def write(s,tab):captured[s]=list(tab)
 panel_stats.save=allocation.save=write
 cases=[]
 for i in range(3):
  for pos in [8,32,64,128,256]:
   for src in refs:
    for rep in range(3):
     for method in arms:
      k=int(method[5:])if method in fixed else (15 if i==0 else pos%5+1)
      n=min(k+1,2+i+pos%3)
      cases.append(dict(group='speed8',key=str(i),source=src,plan=pos,device=0,m=method,rep=rep,k=k,n=n,clip=False,cand=[0]*(k+1),out=[1]*n,common=True,t=.001*(k+2),checks=1,accepted=n-1,waste=k+1-n,reads=1,bursts=1,graph=1,width=k+1,peak=1))
 allocation.allocation(cases);panel_stats.summary(cases,'test')
 assert all(abs(r['ratio']-1)<1e-11 for r in captured['test_pairs_fork']if r['b']in dynamic)
 assert all(t['points']==135 for t in captured['P2_allocation'])
 assert all(t['n']==t['lookup_n']for t in captured['P2_checks'])
 assert all(t['diff']==0 for t in captured['P2_pairs'] if t['a']=='online'and t['b']=='known')
 print('grouped arithmetic and k=15 boundary OK')
if __name__=='__main__':test()
