"""P9, fully local inner selection. Only this comparison trains the entire shortlist within a band."""
from matrix import *
def main():
 for j in [-1,0,1,2]:
  raw=[];last=csvin(u/f'matrix{j}.csv');choices=[]
  for fam,candidates in [('A',A),('B',B)]:
   results=[]
   for f in range(4):
    b=15^(1<<f)
    for q in candidates:
     qq=replace(q,groupfit=True)
     r=oof(qq,b,j)
     row=dict(mask=b,clock=j,family=fam,id=q.id(),label=label(q),params=params(q))
     for g in GG:
      a=subset(r,G[r['i']]==g)
      row[g]=rate(a['n'],a['t']);row[g+'fee']=a['ctrl'].mean();row[g+'calls']=(a['path']!=0).sum()/len(a['i'])
     raw.append(row)
    for g in GG:
     q=replace(select(raw,b,fam,g,j),groupfit=True)
     choices.append(dict(clock=j,family=fam,group=g,fold=f,chosen=label(q)))
     results.append(evaluate(fit(q,g,b,j),I(g,1<<f)))
   a=combine(results)
   for d in last:
    if d['phase']=='P9' and d['method']==fam+'_U1':d.update(metrics(subset(a,G==d['group'])))
   np.savez_compressed(u/f'panel{j}/P9_{fam}_U1.npz',**a)
   print('local',j,fam,flush=True)
  csvout(u/f'local{j}.csv',raw);csvout(w/f'local_choices{j}.csv',choices);csvout(u/f'matrix{j}.csv',last)
if __name__=='__main__':main()
