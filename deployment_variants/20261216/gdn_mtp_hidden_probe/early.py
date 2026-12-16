"""Score early mismatched-cache cases only with independently replayed labels. No diagnostic speeds."""
from metrics import *
def supplementary():
 raw=read(I/'links/records.json');p=I/read(I/'tags.json')['capture']
 summary=[];records=[]
 for g in glist:
  rows={r['hash']:r for x in read(p/'pilot.json') if x['group']==g for r in read(p/'prefixes'/(x['key']+'.json')) if len(r['rows'])==45}
  items=lines(O/'capture.csv');extras={int(x['id']):x['prefix'] for x in items if x['group']==g and x['same_cache']=='0' and x['prior_reason']==x['recaptured_reason']=='' and x['same_metrics_ring']=='1'}
  q=test(g,0)
  for f in range(4):
   bit=15^one(f);z=stopped(g,bit,one(f),'V3')
   z=view(z,np.isin(z['index'],list(extras))&(classes(z)<3))
   if not len(z['index']):continue
   T=fitclock(0);a=build(g,z,bit,T,valclock(0))
   i=a['i'];m=a['m'];x=X[i,m-1];prob=a['p'];le=a['legal']
   h2=np.column_stack((a['feat'][2],x[:,3],ctx[i],(prob*(1-prob)).sum(1),np.sum(prob*(J[None,:]>m[:,None]),1),np.where(le,expected(prob,m)-a['rho']*a['dt'],0)))
   with open(U/'fit'/f'{g}-{f}-0-projectors.pkl','rb') as stream:proj0=pickle.load(stream)
   with open(U/'fit'/f'{g}-{f}-0.pkl','rb') as stream:mo=pickle.load(stream)['models']
   v=(np.stack([np.load(p/'vectors'/(extras[j]+'.npy')) for j in i]).astype(np.uint32)<<16).view('f')
   tt=proj(v[:,0],proj0['t'])[:,:16];dd=proj(v[np.arange(len(i)),m],proj0['d'])[:,:16]
   scores={}
   for key,x in [('H2',h2),('H3',np.c_[h2,dd]),('H4',np.c_[h2,tt]),('H5',np.c_[h2,dd,tt])]:
    par=mo[key];scores[key]=expit(np.c_[std(x,par['sc']),np.ones(len(x))]@par['cl'])
   for j,w in enumerate(i):
    n=next(r['accepted'] for r in rows[extras[w]]['rows'] if r['k']==15)
    for label,index,obs in [('T3p1',2,n>=m[j]+1),('T4',9,n<m[j])]:
     records.append(dict(group=g,prompt=K[w],id=w,m=m[j],prefix=extras[w],task=label,new_L=n,truth=int(obs),**{k:a[j,index] for k,a in scores.items()}))
  for task,idx in [('T3p1',2),('T4',9)]:
   more=[r for r in records if r['task']==task and r['group']==g]
   for key in ['H2','H3','H4','H5']:
    yy=q['y'][:,idx];p0=q['out_'+key][:,idx]
    if not more:continue
    a=np.array([v['truth'] for v in more]);b=np.array([v[key] for v in more])
    summary.append(dict(group=g,task=task,method=key,additional=len(a),primary_ap=ap(yy,p0),early_ap=ap(a,b),combined_ap=ap(np.r_[yy,a],np.r_[p0,b])))
 if records:write(O/'early.csv',summary);write(O/'early_predictions.csv',records)
if __name__=='__main__':supplementary()
