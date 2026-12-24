"""Read-only interim on stage-checked per-card data for short tasks. No extrapolation."""
import csv,os,sys,itertools,collections,pathlib,math
import numpy as np
R=pathlib.Path(os.environ['RUN']);s=R/(R.name+'_short')
read=lambda p:list(csv.DictReader(p.open()))
d=sum((read(s/f'checks/validated{i}.csv') for i in range(2)),[])
A=['AR','FULL40','STATIC40','NOLOCK40','NOEXT40']
for mo in ['9B','4B']:
 x=[u for u in d if u['model']==mo]
 if len(x)<1920:continue
 rng=np.random.Generator(np.random.PCG64(446))
 for ds in ['MT','GSM','HE']:
  groups=collections.defaultdict(list)
  for u in read(s/'selection.csv'):
   if u['dataset']==ds:groups[u['gpu'],u['stratum']].append(u['unit'])
  estimates=[]
  for gpu in ['0','1']:
   data=[z for z in x if z['gpu']==gpu and z['dataset']==ds];assert len(data)==320 and all(z['ids_equal']=='1' for z in data)
   times=collections.defaultdict(float)
   for z in data:times[z['unit'],z['arm']]+=float(z['decode_seconds'])
   agg=np.zeros((50001,5))
   for (g,h),uu in sorted(groups.items()):
    if gpu!=g:continue
    n=len(uu);rr=rng.multinomial(n,np.ones(n)/n,size=50000)
    agg+=np.vstack([np.ones(n),rr])@np.array([[times[u,a]for a in A]for u in sorted(uu)])
   estimates.append(agg[:,[0,2,3,3,4]]/agg[:,[1,1,1,4,1]])
  eff=100*(np.sqrt(estimates[0]*estimates[1])-1)
  print(mo,ds,'ARx',round(1+eff[0,0]/100,3))
  for j,row in enumerate(['pred','stop','lock','extend'],1):
   val=eff[1:,j];b=np.percentile(val,[0.125,99.875] if j<=2 else [2.5,97.5])
   print(row,' '.join('%.3f'%v for v in (eff[0,j],*b,*[100*(e[0,j]-1) for e in estimates])))
