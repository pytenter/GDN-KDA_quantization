"""Post-hoc explicit survival tail-sum control. No change to the predeclared fixed-width F2."""
from learn import *
from evaluate import paired
def plus(z):
 p=z['p'];tail=(p*(J>z['m'][:,None])).sum(1)
 z['feat']=[np.column_stack([z['feat'][j],tail]) for j in [2,3]]
 return z
rows=[];save={}
for g in glist:
 data=cat([load(R/f'pred-V3-{g}-{c}.npz') for c in range(3)])
 i=data['id'];test=paired(i)
 for f in [0,1]:
  for meth in ['M3','M4','M5']:
   name=f'{meth}_F{f+2}plus';values=np.zeros((len(i),3))
   for r in range(3):
    T=fitclock(r)
    for fold in range(4):
     b=15^one(fold)
     tr=plus(build(g,trainstops(g,b),b,T,T))
     va=plus(build(g,stopped(g,b,one(fold),'V3'),b,T,valclock(r)))
     model=fitmodel(tr,meth,f);score=infer(va,model)
     idx=(data['rep']==r)&(cv[i]==fold)&(data['stage']<3)
     assert np.array_equal(i[idx],va['i'])
     values[idx]=np.where(va['legal'],score,0)
     save[f'{g}_{r}_{fold}_{name}']=model
   sc=data['stage'];act=choose(values,data['legal']);m=data['m'];k=m+np.r_[0,DS][act]
   s=data['orig_sec']+take(data['dt'],act)+data['M5__new']*fees[g][1]+data['M5__fore']
   y=pick(n[i],k);rec=dict(y=y,sec=s)
   baseline=meth+'_F'+str(f+2)
   np.savez_compressed(R/f'tail-{g}-{name}.npz',id=i,rep=data['rep'],m=m,k=k,y=y,sec=s,values=values)
   rows.append(dict(group=g,method=name,dim=tr['feat'][f].shape[1],params=params(model),tps=rate(y,s),base=baseline,mae=abs(values-data['truth'])[data['legal']].mean(),**test(rec,{q:data[baseline+'__'+q] for q in ['y','sec']})))
write(O/'tail_feature.csv',rows)
with (R/'models'/'tail.pkl').open('wb') as fp:pickle.dump(save,fp,protocol=4)
