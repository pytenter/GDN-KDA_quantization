from tables import *
def features(k,method):
 k=np.array(k,float)
 if method=='table':return np.eye(15)[k.astype(int)-1]
 x=np.column_stack((k*0+1,k))
 return x if method=='linear' else np.column_stack((x,np.maximum(k-4,0),np.maximum(k-8,0)))
def fit(data,method):
 a=np.array([[int(x['k']),x['ms']] for x in data])
 coef=np.linalg.lstsq(features(a[:,0],method),a[:,1],rcond=None)[0]
 pred=features(np.arange(1,16),method)@coef
 return coef,pred
def vector(g,key):
 return np.array([np.mean([v[key] for v in g if int(v['k'])==k]) for k in range(1,16)])
def summarize(c,phase,m,split,y,z,n,a):
 e=z-y;j=int(np.argmax(abs(e)))
 return dict(cell=c,cost=phase,method=m,split=split,coefficients=a.tolist(),slope=a[1] if m=='linear' else None,r2=1-(e@e)/max(np.sum((y-y.mean())**2),1.e-18),rmse=np.sqrt(np.mean(e**2)),max_abs=abs(e[j]),max_k=j+1,max_rel=np.max(abs(e)/y),max_rel_k=1+np.argmax(abs(e)/y),predicted_best=1+np.argmax(n/z) if z.min()>0 else None,actual_best=1+np.argmax(n/y),spearman=rank(n/y,n/z) if z.min()>0 else None)
def rank(x,y):return np.corrcoef(np.argsort(np.argsort(x)),np.argsort(np.argsort(y)))[0,1]
def run():
 base=load('strict_branches.csv');profile=[x for x in load('profiles.csv') if x['strict']=='1']
 actual={(x['key'],x['anchor'],x['k'],x['repeat']):int(x['wall_ns']) for x in base}
 fits=[];fold=[];same=[];curve=[]
 for cost,data in [('wall',base),('target',profile)]:
  for r in data:
   r['ms']=int(r['wall_ns'])/1e6 if cost=='wall' else float(r['target_ms']);r['n']=int(r['N'])
   assert r['ms']>0
  for c,g in by(data,lambda r:r['cell']).items():
   prev=None
   for k,v in sorted(by(g,lambda x:int(x['k'])).items()):
    ms=np.mean([a['ms'] for a in v]);n=np.mean([a['n'] for a in v])
    row=dict(cell=c,cost=cost,k=k,prompts=len({x['key']for x in v}),obs=len(v),ms=ms,ms_token=ms/n,N=n,context=np.mean([int(a['context']) for a in v]),merge_rate=1.,restore=np.mean([int(a['restore_ns']) for a in v])/1.e6,switch=np.mean([int(a['switch_ns']) for a in v])/1.e6)
    if prev:row.update(delta_ms=ms-prev['ms'],delta_N=n-prev['N'])
    if cost=='target':
     for phase in ('proposal','target','accept','commit','extend','whole'):
      row[phase+'_ms']=np.mean([float(a[phase+'_ms']) for a in v])
     row['perturbation']=sum(int(a['wall_ns']) for a in v)/sum(actual[a['key'],a['anchor'],a['k'],a['repeat']] for a in v)
    prev=row;curve.append(row)
    for (n,l),s in by(v,lambda a:(a['N'],a['L'])).items():
     u=dict(cell=c,cost=cost,k=k,N=n,L=l,obs=len(s),ms=np.mean([a['ms'] for a in s]))
     if cost=='target':
      for stage in ('commit_ms','extend_ms'):u[stage]=np.mean([float(a[stage]) for a in s])
     same.append(u)
   for method in ('linear','table','segmented'):
    for which in ('all','0','1','2','3'):
     train=g if which=='all' else [a for a in g if a['fold']!=which]
     test=g if which=='all' else [a for a in g if a['fold']==which]
     if not train or not test:continue
     a,z=fit(train,method);y=vector(test,'ms');n=vector(test,'n')
     r=summarize(c,cost,method,which,y,z,n,a)
     err=np.array([x['ms']-z[int(x['k'])-1] for x in test])
     r['request_window_rmse']=np.sqrt(np.mean(err**2));fits.append(r)
     for i in range(15):fold.append(dict(cell=c,cost=cost,method=method,split=which,k=i+1,observed=y[i],predicted=z[i],N=n[i]))
 write('T4_curve.csv',curve);write('T4_fits.csv',fits);write('T4_same_N.csv',same);write('T4_validation.csv',fold)
if __name__=='__main__':run()
