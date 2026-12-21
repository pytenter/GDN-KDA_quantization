"""Diagnostics only, never used in fitting or selecting models."""
from train43 import *
z=read(Z/'models.json')
out=[]
for b in BANDS:
 sums=[]
 for f,u in z.items():
  ix=(bands==b)&(fold==int(f))
  r=u['prices'][b];charge=np.array(r['charge'],'f')
  def at(x):
   a=predict(x,base[f]['heads'],1)
   q=calibrated(a,*np.asarray(u['cal'][b][0],'f'))
   h,v=features(q,charge,1)
   def g(arm):
    mu,sd,w,bias=[np.array(t,'f') for t in u['d2'][arm][0]]
    return ((h-mu)/sd).clip(-12,12)@w+bias
   return a,q,v,g('D'),g('D0')
  old,q,v,g,g0=at(X[ix]);grid=at(np.linspace(0.,1.,10001)[:,None])
  y=ys[ix,3]
  margins=v[:,3]-v[:,2];maxlong=v[:,3:].max(1)-v[:,:3].max(1)
  sums.extend(zip(old[:,3],q[:,3],y,margins,maxlong,g[:,0],g[:,1],g0.max(1),v.argmax(1)+1))
  out.append(dict(band=b,fold=f,n=len(v),kmax_grid=int(grid[2].argmax(1).max()+1),p4_max_grid=float(grid[1][:,3].max()),p4_mean=float(q[:,3].mean()),p4_max=float(q[:,3].max()),freq=float(y.mean()),marginal_ms=1000*(r['seconds'][3]-r['seconds'][2]),threshold=float(charge[3]-charge[2]),max_long_adv=float(maxlong.max()),gain1max=float(g[:,0].max()),gain2max=float(g[:,1].max()),grid_gain_max=float(grid[3].max()),D0check=int((g0.max(1)>0).sum()),fee1_ms=r['fees'][1]*1e3,fee2_ms=r['fees'][2]*1e3))
  print(b,f,'p4_max,cutoff,delta_ms',*[round(out[-1][tag],4) for tag in ('p4_max','threshold','marginal_ms')],'max_d',round(g.max(),5),'grid kmax',out[-1]['kmax_grid'],'grid gmax',round(out[-1]['grid_gain_max'],4))
 a=np.array(sums)
 print('band',b,'means',a.mean(0).round(5),'max',a.max(0).round(5),'no-cost positive',int((a[:,7]>0).sum()),'true >=4',int(a[:,2].sum()),'p4 above',int((a[:,3]>0).sum()))
table(P/'first_action.csv',out)
for stage in ('panel','naturalA','naturalB'):
 d=defaultdict(list)
 for p in paths(stage):
  u=read(p)
  if stage=='panel':
   for f in u['files']:
    if f.endswith('.cost'):
     for name,t in read(f)['variants'].items():
      if name in ('D','D0'):d[band(meta[u['key']]),name].append(t)
  elif u['method'] in ('D','D0'):d[band(meta[u['key']]),u['method']]+=read(D/u['doc'])['trace']['rounds']
 for k,items in d.items():print(stage,k,Counter(r['k'] for r in items),sum(len(r['actions'])>1 for r in items))

