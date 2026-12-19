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
from online_stats import pair,holm
from oracle import solve
THRESH=[0,.1,.2,.3,.4,.5,.6,.7,.8,.9,.95,.99,.999,.9999,1.]
def verify_opt(n,t,g,expected):
 # Independent root of sum max(N - rho*T). Aggregate by request before maximizing.
 groups=np.unique(g,return_inverse=True)[1];a=np.zeros((groups.max()+1,n.shape[1]));b=np.zeros_like(a)
 np.add.at(a,groups,n);np.add.at(b,groups,t/1e9)
 lo=0.;hi=(a/b).max()*1.01
 for _ in range(55):
  mid=(lo+hi)/2
  if np.max(a-mid*b,axis=1).sum()>0:lo=mid
  else:hi=mid
 assert math.isclose(lo,expected,rel_tol=1e-9)
def actionset(p):
 out={}
 for threshold in THRESH:
  for short in range(1,5):
   for long in range(short+1,5):
    out['once',threshold,short,long]=np.where(p[:,0]<threshold,short,long)
  out['stop',threshold,0,4]=1+np.cumprod(p[:,:3]>=threshold,axis=1).sum(1)
 return out
def values(n,t,k,refs):
 a=np.arange(len(k));out=[]
 for i,q in enumerate(refs):
  count=float(n[i,k[i]-1]);dt=float(t[i,k[i]-1])
  out.append(dict(key=q[0],anchor=q[1],cell=q[2],k=int(k[i]),decode_n=count,n=count,total_ns=dt,decode_ns=dt))
 return out
def rate(v):return sum(x['n'] for x in v)*1e9/sum(x['total_ns'] for x in v)
def score(a,b):
 p=pair(a,b)
 return {k[7:]:v for k,v in p.items() if k.startswith('decode_')}
def run():
 meta=paneldata();strict=load('strict_branches.csv');features=by(load('features.csv'),xy);labels=load('labels.csv')
 bounds=[];rules=[];choices=[];selections=[];curves=[];validity=[];sensitivity=[]
 for family in ('oct','offset'):
  for length in ['8K','32K']:
   a=[r for r in strict if r[family]=='1' and r['cell'].startswith(length+'-')]
   if not a:continue
   ids,n,t,sw=read_matrix(a)
   keys=np.array([q[0] for q in ids]);fold=np.array([int(meta[x]['fold']) for x in keys])
   refs=[(k,u,meta[k]['cell']) for k,u in ids]
   pred=np.asarray([[float(x['max_probability']) for x in sorted(features[i],key=lambda x:int(x['m']))] for i in ids])
   labs=by([r for r in labels if r['strict']=='1' and r[family]=='1' and r['cell'].startswith(length+'-')],lambda r:int(r['k']))
   full=n.sum(2);cost=t.sum(2);trials=np.arange(len(ids));nested=all(int(q['chain_same']) for k in range(1,5) for q in labs[k])
   d=dict(length=length,anchors=family,starts=len(ids),keys=len(set(keys)))
   for k in range(1,16):
    fail=sum(int(r['chain_same'])==0 for r in labs[k]);l=[int(r['L']) for r in labs[k]]
    assert len(l)==len(ids)
    curves.append(dict(d,k=k,N=full[:,k-1].mean()/3,L=np.mean(l),first_reject=np.mean(np.array(l)==0),accepted_all=np.mean(np.array(l)==k),right_censor=sum(int(r['right_censored']) for r in labs[k]),not_nested=fail,ms=cost[:,k-1].mean()/3e6,tok_s=full[:,k-1].sum()*1e9/cost[:,k-1].sum(),switch_us=sw[:,k-1].mean()/1e3))
   for width in [4,15]:
    v={}
    for kind in ('fixed','prompt','round'):
     est,ix=solve(full[:,:width],cost[:,:width],kind,keys)
     groups=keys if kind=='prompt' else (trials if kind=='round' else np.zeros(len(keys)))
     verify_opt(full[:,:width],cost[:,:width],groups,est)
     val=[]
     for i in range(3):
      rate0,act=solve((full-n[:,:,i])[:,:width],(cost-t[:,:,i])[:,:width],kind,keys)
      val.extend(values(n[:,:,i],t[:,:,i],act,refs))
      for j,q in enumerate(refs):choices.append(dict(length=length,family=family,max_k=width,kind=kind,key=q[0],anchor=q[1],test=i+1,k=act[j],ideal=ix[j]))
     v[kind]=val
     bounds.append(dict(d,max_k=width,kind=kind,tok_s=rate(val),same_clock=est,**score(val,v['fixed'])))
   validity.append(dict(d,first_four_nested=nested))
   if not nested:continue
   candidates=actionset(pred);oof=defaultdict(list)
   for f in range(4):
    train=fold!=f;test=fold==f
    if not test.any():continue
    for kind in ['fixed4','fixed15','once','stop']:
     if kind.startswith('fixed'):options={(kind,0,k,k):np.full(len(ids),k) for k in range(1,int(kind[5:])+1)}
     else:options={x:q for x,q in candidates.items() if x[0]==kind}
     def objective(x):
      v=options[x][train]-1
      return full[trials[train],v].sum()*1e9/cost[trials[train],v].sum()
     choice=max(options,key=objective);action=options[choice]
     val=values(full,cost,action,refs)
     testobs=[q for q,ok in zip(val,test) if ok]
     oof[kind]+=testobs
     selections.append(dict(d,held=f,kind=kind,threshold=choice[1],short=choice[2],long=choice[3],training=objective(choice),test=rate(testobs)))
   for kind,val in oof.items():
    # Each action is evaluated on three clocks from the same replay start.
    rho=rate(oof['fixed4']);saving=(sum(x['n'] for x in val)*1e9/rho-sum(x['total_ns'] for x in val))/(3*len(val))
    row=dict(d,kind=kind,tok_s=rate(val),budget_us=saving/1000,**score(val,oof['fixed4']),**{'vs15_'+k:v for k,v in score(val,oof['fixed15']).items()})
    rules.append(row)
    if kind in ('once','stop'):
     for us in (0,10,25,50,100,200,500,1000):
      sensitivity.append(dict(d,kind=kind,fee_us=us,tok_s=sum(x['n'] for x in val)*1e9/(sum(x['total_ns'] for x in val)+3*len(val)*us*1000)))
 # Multiplicity across all threshold rules, including secondary start families.
 familytests=[(r[prefix+'p'],i,prefix) for i,r in enumerate(rules) if r['kind'] in ('once','stop') for prefix in ('','vs15_')]
 prev=0
 for j,(p,i,prefix) in enumerate(sorted(familytests)):
  prev=max(prev,min(1.,(len(familytests)-j)*p));rules[i][prefix+'holm']=prev
 for p,r in [('T5_cost.csv',curves),('T6_bounds.csv',bounds),('T6_actions.csv',choices),('T7_oof.csv',rules),('T7_folds.csv',selections),('T7_nesting.csv',validity),('T7_sensitivity.csv',sensitivity)]:write(p,r)
if __name__=='__main__':run()
