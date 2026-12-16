from models import *
from scipy.stats import rankdata
def test(g,rep):
 return cat([load(U/'fit'/f'{g}-{f}-{rep}.npz') for f in range(4)])
def feats(a):return [k[4:] for k in a if k.startswith('out_')]
def mean(a):return a.mean() if len(a) else None
def frac(x,y):return x/y if y else None
def confusion(y,p):
 ok=p>=.5
 tp=y@ok
 return dict(prec=frac(tp,ok.sum()),recall=frac(tp,y.sum()),f1=frac(2*tp,ok.sum()+y.sum()))
def auc(y,p):
 h=y.sum()
 return frac(y@rankdata(p)-h*(h+1)/2,h*(len(y)-h))
def ap(y,p):
 if not y.sum():return None
 j=np.argsort(-p,kind='stable');a=y[j];b=np.where(np.r_[p[j][1:]!=p[j][:-1],True])[0];k=a.cumsum()[b]
 return np.diff(np.r_[0,k])@(k/(b+1))/k[-1]
def score(y,p):
 p=p.clip(1e-8,1-1e-8)
 return dict(n=len(p),positive=y.sum(),prevalence=y.mean(),auc=auc(y,p),ap=ap(y,p),**confusion(y,p),brier=((y-p)**2).mean(),ece=np.abs(np.bincount((p*10).astype(int),weights=y-p)).sum()/len(y),nll=-np.where(y,np.log(p),np.log1p(-p)).mean())
def ap_mass(y,q,inv,w):
 # Weighted non-interpolated AP at distinct scores. Repeated draws preserve ties.
 j=np.argsort(-q,kind='stable');a=y[j];end=np.where(np.r_[q[j][1:]!=q[j][:-1],True])[0]
 u=w[:,inv[j]]
 hit=np.cumsum(u*a,axis=1)[:,end]
 prec=hit/np.cumsum(u,axis=1)[:,end].clip(min=1)
 return ((hit-np.pad(hit[:,:-1],((0,0),(1,0))))*prec).sum(1)/np.where(hit[:,-1]>0,hit[:,-1],np.nan)
def apci(y,a,b,prompt,perm=True):
 keys,inv=np.unique(prompt,return_inverse=True);nkey=len(keys)
 if not y.sum() or nkey<2 or y.sum()==len(y):return {}
 gain=ap(y,a)-ap(y,b);rng=np.random.default_rng(446)
 W=rng.multinomial(nkey,np.ones(nkey)/nkey,size=10000).astype(float)
 bs=np.concatenate([ap_mass(y,a,inv,w)-ap_mass(y,b,inv,w) for w in np.array_split(W,50)])
 good=np.isfinite(bs);lo,hi=np.quantile(bs[good],[.025,.975])
 u=[]
 for g in keys:
  z=prompt==g
  if 0<y[z].sum()<z.sum():u.append(ap(y[z],a[z])-ap(y[z],b[z]))
 result=dict(diff=gain,lo=lo,hi=hi,boot_valid=good.sum(),prompt_valid=len(u),wins=int(sum(v>1e-9 for v in u)),median=np.median(u) if u else None)
 if perm:
  m=rng.integers(2,size=W.shape);z=np.r_[y,y];v=np.r_[inv,nkey+inv];q=np.r_[a,b];w=np.c_[m,1-m].astype(float)
  null=np.concatenate([ap_mass(z,q,v,m0)-ap_mass(z,q,v,1-m0) for m0 in np.array_split(w,100)])
  result['p']=(1+np.sum(np.abs(null)>=abs(gain)-1e-10))/10001
 return result
def holm(rows):
 val=0.
 for j,r in enumerate(sorted(rows,key=lambda x:x['p'])):
  val=max(val,min(1,(len(rows)-j)*r['p']));r['holm']=val
def order(x):return np.argsort(-x,kind='stable')
def utility(a,act):
 y=take(a['label'],act);sec=take(a['dt'],act);m=a['legal'];best=np.maximum(0,np.where(m,a['label'],-np.inf).max(1));z=act>0
 return dict(extra=take(a['dn'],act).sum(),actions=z.sum(),positive_rate=mean(y[z]>0),recall_positive=frac((y>0).sum(),(best>0).sum()),good=np.maximum(y,0).sum(),wasted_ms=1000*sec[z&(y<=0)].sum(),lost=(best-np.maximum(y,0)).sum(),net=y.sum(),regret=(best-y).mean(),op_precision=mean(best[z]>0),sec=sec.sum())
def decisions(a,k):
 v=a['out_'+k];legal=a['legal'];rec=a['rec']
 act=choose(v[:,-3:],legal)
 base=choose(a['pred'],legal);ut=utility(a,base)
 y=a['y'][:,0];m=ut['actions'];o=order(v[:,0]);at=np.zeros(len(o),bool);at[o[:m]]=True
 d=utility(a,rec*at)
 hit=y[o].cumsum();pb=hit/(1+np.arange(len(hit)))
 point=hit[pb>=.50].max(initial=0)/max(1,y.sum())
 # Retrospective equal spending operating points only. No deployment choices from these labels.
 dt=take(a['dt'],rec)[o];g=take(a['label'],rec)[o]
 def stopbudget(cost,cap):return np.flatnonzero(np.cumsum(cost)>cap+1e-10)[0] if cost.sum()>cap else len(o)
 t=stopbudget(dt,ut['sec']);w=stopbudget((g<=0)*dt,ut['wasted_ms']/1000)
 return dict(**utility(a,act),mae=np.mean(abs(a['label']-v[:,-3:])[legal]),rmse=np.sqrt(np.mean(((a['label']-v[:,-3:])**2)[legal])),positive_acc=((a['label']>0)==(v[:,-3:]>0))[legal].mean(),matched_n=m,matched_prec=d['op_precision'],matched_gain=d['good'],matched_net=d['net'],m5_net=ut['net'],at_p50_recall=point,error_budget_ms=ut['wasted_ms'],matched_waste_gain=np.maximum(g[:w],0).sum(),time_cap=ut['sec'],used=dt[:t].sum(),at_time_extra=take(a['dn'],rec)[o[:t]].sum(),at_time_N=(a['m'].clip(max=15)*0+1+np.minimum(a['m'],L[a['i']])).sum()+take(a['dn'],rec)[o[:t]].sum())
def operating(a,g,k):
 o=order(a['out_'+k][:,0]);rec=a['rec'];arr=[]
 for v in np.arange(0,101,2):
  take0=np.zeros(len(o),bool);take0[o[:round(v*len(o)/100)]]=1
  arr.append(dict(group=g,method=k,pct=v,**utility(a,take0*rec)))
 return arr
def analyse():
 rec=paper();table=[];points=[];hyp=[];cal=[];prdata=[];depth=[];summ=[];logs=[];allpred=[]
 for g in glist:
  arr=[test(g,r) for r in range(3)];a=arr[0];keys=feats(a)
  assert all(np.array_equal(t1['i'],a['i']) for t1 in arr)
  for k in keys:
   out='out_'+k
   for rep,q in enumerate(arr):
    for ix,tag in enumerate(tags):
     ok=q['valid'][:,ix];y=q['y'][ok,ix];p=q[out][ok,ix]
     row=dict(group=g,rep=rep,task=tag,method=k,prompts=len(set(K[q['i'][ok]])),**score(y,p))
     if ix==0:row.update(decisions(q,k))
     if ix in [6,7,8]:
      vals=[]
      for d in np.unique(q['m'][ok]):
       j=q['m'][ok]==d;ar=ap(y[j],p[j]);base=y[j].mean()
       if 0<base<1:vals.append((j.sum(),ar,base))
       depth.append(dict(group=g,rep=rep,method=k,task=tag,m=d,n=j.sum(),ap=ar,base=base))
      if vals:row.update(depth_adjusted_ap=np.average([v[1] for v in vals],weights=[v[0] for v in vals]),depth_adjusted_lift=np.average([v[1]-v[2] for v in vals],weights=[v[0] for v in vals]))
     table.append(row)
   if k in ['H0','H1','H2','H3','H4','H5','H6','H8','H9','H2tok','H5tok']:
    points+=operating(cat(arr),g,k)
    for q in arr[:1]:
     y=q['y'][:,0];o=order(q[out][:,0]);hits=y[o].cumsum()
     prdata.extend(dict(group=g,method=k,rank=j+1,recall=x/y.sum(),precision=x/(j+1)) for j,x in enumerate(hits))
  for rep,q in enumerate(arr):
   for j,i in enumerate(q['i']):
    logs.append(dict(group=g,rep=rep,id=i,prompt=K[i],prefix=A['prefix'][i],fold=cv[i],m=q['m'][j],stage=q['stage'][j],L=L[i],p1=q['H0'][j,1],m5_rec=DS[q['rec'][j]-1],**{nm:q['y'][j,l] for l,nm in enumerate(tags) if q['valid'][j,l]},**{k:q['out_'+k][j,0] for k in keys}))
   np.savez_compressed(U/f'predictions-{g}-{rep}.npz',**q)
  # Repeats are not new prompts. AP is evaluated on clock-stacked rows, grouped bootstrap draws the whole question.
  c=cat(arr);y=c['y'][:,0];ix=c['i'];pred=lambda key:c['out_'+key][:,0]
  for k,l in [('H3','H2'),('H4','H2'),('H5','H2'),('H6','H5'),('H5','H8'),('H5','H9')]:
   print(g,k,l,flush=True)
   hyp.append(dict(group=g,method=k,ref=l,**apci(y,pred(k),pred(l),K[ix])))
  for k in keys:
   row=dict(group=g,method=k,**score(y,pred(k)),**decisions(c,k))
   row['ap_rotation_mean']=np.mean([ap(q['y'][:,0],q['out_'+k][:,0]) for q in arr])
   row['dim']=next(int(v['dim']) for v in lines(O/'parameters.csv') if v['method']==k)
   row['params']=next(int(v['params']) for v in lines(O/'parameters.csv') if v['method']==k)
   for tag in ('n','positive','extra','good','actions','lost','wasted_ms','net','sec','matched_n','matched_net','matched_gain','m5_net','error_budget_ms','matched_waste_gain','time_cap','used','at_time_N','at_time_extra'):row[tag]/=3
   summ.append(row)
 holm(hyp)
 for name,rows in [('table3',summ),('metrics',table),('controlled_depth',depth),('curves',points),('pr',prdata),('hypotheses',hyp),('predictions.csv.gz',logs)]:write(O/(name if name.endswith('.gz') else name+'.csv'),rows)
 stable=all(x['diff']>0 and (x['ref']!='H2' or x['lo']>0) for x in hyp if x['method']=='H5')
 dump(O/'gate.json',dict(expand=bool(stable),joint=bool(stable),basis='H5 against H2, H8, H9 at both lengths'))
if __name__=='__main__':analyse()
