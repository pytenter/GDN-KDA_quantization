"""Paired local upper bounds and price of the next proposal. No trained policy."""
from tables import *
from oracle import panel,solve
def group_rows(rows):
 return [*sorted(by(rows,lambda r:r['cell']).items()),('all',rows)]
def xy(r):return r['key'],int(r['anchor'])
def read_matrix(r):
 a=by(r,xy);ids=sorted(a)
 n=np.zeros((len(ids),15,3),int);t=n.copy();extra=n.copy()
 for i,key in enumerate(ids):
  for v in a[key]:
   j=int(v['k'])-1;u=int(v['repeat'])-1
   assert n[i,j,u]==0
   n[i,j,u]=int(v['N']);t[i,j,u]=int(v['wall_ns']);extra[i,j,u]=int(v['switch_ns'])
 assert (n>0).all() and (t>0).all() and (n==n[:,:,:1]).all()
 return ids,n,t,extra
def bootstrap(n,t,keys,rng,count=10000):
 # Resample complete questions. Refit the ratio-of-sums actions under each set of weights.
 key,ix=np.unique(keys,return_inverse=True);b=len(key)
 freq=rng.multinomial(b,[1/b]*b,size=count)
 gn=np.zeros((b,15));gt=np.zeros_like(gn)
 np.add.at(gn,ix,n);np.add.at(gt,ix,t/1.e9)
 fk=(freq@gn)/(freq@gt)
 speed=[fk[:,2],fk.max(1)]
 for N,T,w in [(gn,gt,freq),(n,t/1.e9,freq[:,ix])]:
  last=speed[-1].copy()
  for _ in range(32):
   rows=np.arange(len(N));res=[]
   for i in range(0,count,512):
    p=np.argmax(N-last[i:i+512,None,None]*T,axis=2)
    wi=w[i:i+512]
    res.append((wi*N[rows,p]).sum(1)/(wi*T[rows,p]).sum(1))
   now=np.concatenate(res)
   if np.max(abs(now-last))<1.e-9:break
   last=now
  speed.append(now)
 return np.array(speed)
def bounds(data,all_data):
 summary=[];actions=[];distribution=[];rng=np.random.default_rng(20261218)
 for view,rows in [('strict',data),('including_tails',[v for v in all_data if int(v['aligned'])])]:
  for cell,r in group_rows(rows):
   if not r:continue
   ids,n,t,extra=read_matrix(r);key=[a for a,_ in ids];distinct=sorted(set(key))
   main=panel(n,t,key);sw=panel(n,t+extra,key)
   freq=bootstrap(n.sum(2).astype(float),t.sum(2).astype(float),key,rng) if view=='strict' and cell!='all' else None
   each=[]
   for i,(a,z) in enumerate(ids):
    p={str(m):int(u[1][i]) for m,u in main.items()}
    actions.append(dict(view=view,cell=cell,key=a,anchor=z,**p))
   for m,(name,(rho,k,med,held)) in enumerate(main.items()):
    j=np.arange(len(k));swapped=sum(len(set(k[np.array(key)==a]))>1 for a in distinct)
    groups=by(range(len(j)),lambda i:key[i])
    def requests(choices):
     return np.array([n[li,choices[li]-1].sum()*1.e9/t[li,choices[li]-1].sum() for li in groups.values()])
    indiv=requests(k)/requests(main['fixed'][1])
    counter=Counter(k.tolist())
    row=dict(view=view,cell=cell,action=name,prompts=len(distinct),snapshots=len(ids),commits=n[j,k-1].sum(),seconds=t[j,k-1].sum()/1e9,tok_s=rho,vs_B03=rho/main[3][0],vs_fixed=rho/main['fixed'][0],vs_prompt=rho/main['prompt'][0],held_tok_s=held,held_vs_fixed=held/main['fixed'][3],median_clock=med,with_switch=sw[name][0],reversals=swapped,median_ratio=np.median(indiv),faster=int((indiv>1).sum()),selected=dict(counter))
    if freq is not None:
     for index,title in [(0,'B03'),(1,'fixed'),(2,'prompt')]:
      row['lo_'+title],row['hi_'+title]=quantile(freq[m]/freq[index])
    summary.append(row)
    for depth in range(1,16):
     distribution.append(dict(cell=cell,view=view,action=name,k=depth,chosen=counter[depth],rate=counter[depth]/len(ids)))
 write('T5.csv',summary);write('oracle_actions.csv',actions);write('oracle_frequency.csv',distribution)
def marginal(data):
 rows=[];local=[];step=[]
 for c,g in group_rows(data):
  if c=='all':continue
  ids,n,t,x=read_matrix(g);length=np.array([a for a,_ in ids]);n=n[:,:,0];t=t.mean(2)/1.e6
  for i,(key,anchor) in enumerate(ids):
   mask=length!=key
   if not np.any(mask):continue
   price=(n[mask].sum(0)/t[mask].sum(0)).max()
   for m in range(1,15):
    dt=t[i,m]-t[i,m-1];dn=n[i,m]-n[i,m-1]
    local.append(dict(cell=c,key=key,anchor=anchor,m=m,extra_draft=m+1,N=int(n[i,m-1]),N2=int(n[i,m]),ms=t[i,m-1],ms2=t[i,m],delta_ms=dt,delta_N=dn,price_tok_s=price*1.e3,net_tokens=dn-price*dt))
  for i in range(15):
   rows.append(dict(cell=c,k=i+1,anchors=len(ids),ms=t[:,i].mean(),ms_per_token=t[:,i].sum()/n[:,i].sum(),committed=n[:,i].mean(),tok_s=1000*n[:,i].sum()/t[:,i].sum()))
 for (c,m),r in by(local,lambda x:(x['cell'],x['m'])).items():
  grouped=by(r,lambda x:x['key']);z=np.array([[len(v),sum(a['net_tokens'] for a in v)] for v in grouped.values()])
  w=np.random.default_rng(20261218).multinomial(len(z),np.ones(len(z))/len(z),10000)@z
  lo,hi=quantile(w[:,1]/w[:,0])
  step.append(dict(cell=c,old=m,added=m+1,prompts=len(z),observations=len(r),extra_ms=np.mean([a['delta_ms'] for a in r]),delta_N=np.mean([a['delta_N'] for a in r]),zero_gain=np.mean([a['delta_N']==0 for a in r]),negative_N=np.mean([a['delta_N']<0 for a in r]),positive_net=np.mean([a['net_tokens']>0 for a in r]),mean_net=np.mean([a['net_tokens'] for a in r]),lo=lo,hi=hi))
 write('fixed_branches.csv',rows);write('T6_extra.csv',step);write('extra_observations.csv',local)
def survival():
 labels=[x for x in load('labels.csv') if int(x['strict'])];feat=load('features.csv')
 surv=[];freq=[];bins=[];segment=[]
 long={xy(x):x for x in labels if int(x['k'])==15}
 assert all(int(a['observed'])==min(int(a['k']),int(a['N'])) for a in labels)
 for c,items in group_rows(labels):
  for k,group in sorted(by(items,lambda a:int(a['k'])).items()):
   L=np.array([int(v['L']) for v in group]);n=len(L)
   freq.append(dict(cell=c,k=k,n=n,zero=int((L==0).sum()),complete=int((L==k).sum()),right_censored=int((L==k).sum()),different_chain=sum(1-int(x['chain_same']) for x in group),**{'ge'+str(m):np.mean(L>=m) if k>=m else None for m in (3,5,8,12,15)}))
   for m in range(1,k+1):
    eligible=int((L>=m-1).sum());passed=int((L>=m).sum())
    surv.append(dict(cell=c,k=k,position=m,at_risk=eligible,passed=passed,first_reject=eligible-passed,total=n,survival=passed/n,conditional=passed/eligible if eligible else None))
 use=[v for v in feat if xy(v) in long and int(v['m'])<=int(long[xy(v)]['L'])+1]
 for (c,b),items in sorted(by(use,lambda v:(v['cell'],min(9,int(10*float(v['chosen']))))).items()):
  bins.append(dict(cell=c,lower=b/10,upper=(b+1)/10,n=len(items),confidence=np.mean([float(x['chosen']) for x in items]),hit=np.mean([int(x['m'])<=int(long[xy(x)]['L']) for x in items])))
 for c,items in by([x for x in load('oracle_actions.csv') if x['view']=='strict'],lambda x:x['cell']).items():
  for a,b in [(1,2),(3,4),(5,7),(8,11),(12,15)]:
   count=sum(a<=int(x['round'])<=b for x in items)
   segment.append(dict(cell=c,start=a,end=b,n=count,total=len(items),rate=count/len(items)))
 write('T6_survival.csv',surv);write('T6_chain.csv',freq);write('T6_confidence.csv',bins);write('T6_best_segments.csv',segment)
if __name__=='__main__':
 D=load('strict_branches.csv');bounds(D,load('all_branches.csv'));marginal(D);survival()
