"""Zero-shot transfer uses neither the destination labels nor its validation ranking."""
from statistics_v3 import *
def run():
 assert not set(ID[I(g8)])&set(ID[I(g32)])
 for j in [-1,0,1,2]:
  rows=csvin(u/f'matrix{j}.csv');raw=csvin(u/f'local{j}.csv');details=[]
  for fam,how,source,target in [('A','U5',g8,g32),('B','U5',g8,g32),('A','U6',g32,g8),('B','U6',g32,g8)]:
   rr=[]
   for f in range(4):
    b=15^(1<<f);q=replace(select(raw,b,fam,source,j),groupfit=True)
    assert q.feat not in ('F14','F124')
    eff=evaluate(fit(q,source,b,j),I(target,1<<f),choose_price('all',b,j))
    rr.append(eff);details.append(dict(src=source,dst=target,fold=f,family=fam,choice=label(q),**metrics(eff)))
   r=combine(rr);np.savez_compressed(u/f'panel{j}/P9_{fam}_{how}.npz',**r)
   for x in rows:
    if x['phase']=='P9' and x['method']==fam+'_'+how:x.update(metrics(r))
  csvout(u/f'matrix{j}.csv',rows);csvout(w/f'transfer_choices{j}.csv',details)
if __name__=='__main__':run()
