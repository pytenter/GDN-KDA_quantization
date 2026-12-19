"""Same-prefix effects using total useful token counts divided by elapsed time sums."""
from features import *
from collections import Counter
def oracle(n,t,ks):
 ks=np.asarray(ks)
 rho=0.
 for j in range(100):
  u=(n[:,ks]-rho*t[:,ks]).argmax(1)
  k=ks[u]
  a=np.arange(len(n));r=n[a,k].sum()/t[a,k].sum()
  if abs(r-rho)<1e-11:return k
  rho=r
 raise ValueError()
def costdata(d):
 aa,starts=observations(d)
 prof=[];cost=[];anchors=[];times=[];ar=[];ors=[]
 old=read(d/'models.json')
 for z in starts:
  ident=dict(key=z['key'],pos=z['pos'],prefix_sha=z['prefix_sha'],fold=z['fold'],band=z['band'],strict=int(z['strict']))
  anchors.append(dict(**ident,remaining=z['remaining'],nested=int(z['nested']),**{k:v for k,v in z.items() if k.startswith(('n0','n1','n2','n3','ms'))}))
  for r in z['branches']:
   k=r['preset'] or 0
   if r['kind']=='profile':
    prof.append(dict(**ident,arm=k,switch_us=r['switch_ns']/1000,**{s+'_ms':e['ms'] for s,e in r['gpu'].items()}))
   if r['kind'] in ('native','wall'):
    times.append(dict(**ident,arm=k,rep=r['rep'],ns=r['wall_ns'],L=r['L'],N=r['N']))
 for band in BANDS:
  boot=Boot(rows(d/'inputs.csv'),band)
  z=[r for r in starts if r['band']==band and r['strict']]
  ix=boot.indexes(z)
  n,t=matrices(z)
  rho=n[:,2].sum()/t[:,2].sum()
  for k in [0,1,2,3]:
   q=[r for r in prof if r['band']==band and r['strict'] and r['arm']==k]
   assert len(q)==len(z)
   p={s:np.mean([r[s] for r in q]) for s in q[0] if s.endswith(('_ms','_us'))}
   stats=dict(band=band,arm=('Native-2' if k==0 else 'P'+str(k)),starts=len(z),runs=3*len(z),N=n[:,k].sum()*3,wall_s=t[:,k].sum()*3/1000,ms=t[:,k].mean(),tok_s=n[:,k].sum()*1000/t[:,k].sum(),**p)
   if k>=2:
    delta=t[:,k]-t[:,k-1]
    mean=delta.mean();price=rho*mean
    prev=np.array([old[str(x['fold'])]['cost'][band]['charge'][1]-old[str(x['fold'])]['cost'][band]['charge'][0] for x in z])
    bs=boot.dist(ix,delta,np.ones(len(z)));lo,hi=ci(bs)
    stats.update(delta_ms=mean,lo_ms=lo,hi_ms=hi,price=price,old_price=prev.mean(),actual_survival=np.mean(n[:,k]>n[:,k-1]))
   else:stats.update(delta_ms='',lo_ms='',hi_ms='',price='',old_price='',actual_survival='')
   cost.append(stats)
  for ks in [[1,2],[2,3],[1,2,3]]:
   k=oracle(n,t,ks)
   ni=n[np.arange(len(k)),k];ti=t[np.arange(len(k)),k]
   speed=ni.sum()/ti.sum()
   # Resample all prompts together with their repeats. Re-optimize hindsight on each draw.
   low,high=oracle_ci(n,t,ks,boot,ix)
   s=''.join(map(str,ks))
   ors.append(dict(band=band,oracle=s,starts=len(z),tok_s=1000*speed,lift=100*(speed/rho-1),lo=low,hi=high,**{'k%d'%i:sum(k==i) for i in (1,2,3)}))
   ar.extend(dict(band=band,key=x['key'],pos=x['pos'],oracle=s,k=kk) for x,kk in zip(z,k))
 for name,data in [('T2_cost',cost),('ordered_wall',times),('stage_profiles',prof),('anchors_measured',anchors),('oracle_decisions',ar),('oracle',ors)]:write(d/(name+'.csv'),data)
def oracle_ci(n,t,ks,boot,ix):
 v=boot.c[:,ix];base=v@n[:,2]/(v@t[:,2]);a,b=n[:,ks].T,t[:,ks].T
 rho=base.copy()
 for i in range(12):
  # Maximizing independently per prefix for the same aggregate price.
  # Partition the price axis wherever any possible action changes.
  points=[]
  for j in range(len(ks)):
   for l in range(j):
    y=b[j]-b[l]
    points.extend(((a[j]-a[l])[y!=0]/y[y!=0]).tolist())
  h=np.searchsorted(sorted(points),rho)
  values,first=np.unique(h,return_index=True)
  rates=rho.copy()
  for f in first:
   use=h==h[f];idx=(a-b*rho[f]).argmax(0);v0=v[use]
   rates[use]=(v0@a[idx,np.arange(len(ix))])/(v0@b[idx,np.arange(len(ix))])
  if np.max(abs(rates-rho))<=1e-12:break
  rho=rates
 return ci(100*(rates/base-1))
def matrices(z):
 return [np.array([[x[p+str(k)] for k in range(4)] for x in z]) for p in ['n','ms']]
if __name__=='__main__':costdata(Path(sys.argv[1]))
