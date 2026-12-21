"""CPU-only paired diagnostics. Original stores read-only. No policy or request writes."""
from train43 import *
from pathlib import Path
from scipy.stats import rankdata
from collections import Counter
from copy import deepcopy
import gzip,io
out=Path(os.environ['EX'])
pub=out/'public'
fees=[0,50,100,200,300,500,1000,1500]
models=read(Z/'models.json')
assert sha(Z/'models.json')==read(Z/'ready.json')['sha']
for s in masks(1)+masks(2):
 files=list(Z.glob(group(s)+'-*.json'))
 assert len(files)==1
 item=read(files[0]);assert item['train']==names(s)
 heads[s]=item['heads']
for s in masks(3):
 f,=full-s;heads[s]=base[str(f)]['heads']
T,pairs=costs()
assert T.shape==(246,15)
cache=read(Z/'all.json')
cc={s:cache[group(s)]['cal'] for s in masks(2)+masks(3)}
pp={s:cache[group(s)]['prices'] for s in masks(2)+masks(3)}
for s in pp:assert pp[s]==price(s,T,pairs)
def audit(g,regs,arm,values):
 # Backward check of all counterfactual utility updates for this outer fold.
 seen={};audits=0
 for i,method,m,k,op,arg,u,v,y,gs in values:
  assert arm==method and fold[i] in g
  p=regs[g-{int(fold[i])}][bands[i]]
  fee=p['fees'] if arm=='D' else [0.,0.,0.]
  rho=p['rho']
  assert abs(u-(N[i,k-1]-rho*T[i,k-1]))<1.e-9
  for b in (1,2):
   if m+b>=15:continue
   y0=seen[i,m+b]-u-rho*fee[b]
   assert abs(y0-y[b-1])<1e-9;audits+=1
  opts=[b for b in (1,2) if b+m<15 and gs[b-1]>0]
  step=max(opts,key=lambda b:gs[b-1]) if opts else 0
  assert (op,arg)==(('CHECK',step) if step else ('LOCK',k))
  gold=seen[i,m+step]-rho*fee[step] if step else u
  assert abs(gold-v)<1e-9
  seen[i,m]=v
 assert len(seen)==14*int(np.isin(fold,list(g)).sum())
 return audits
def refit():
 records=[];picks=[];detail=[];sv=[]
 for tag in ['D','D0']+fees:
  prices=deepcopy(pp)
  if tag not in ('D','D0'):
   for s,cost in prices.items():
    for b in BANDS:cost[b]['fees'][1:]=[tag*1.e-6]*2
  arm='D0' if tag=='D0' else 'D'
  for S in masks(3):
   f,=full-S;u=deepcopy(models[str(f)])
   values=[];reg=learn(S,arm,T,prices,cc,values)
   count=audit(S,prices,arm,values)
   if tag in ('D','D0'):
    assert reg==u['d2'][arm]
    old=[v for v in read(Z/f'ledger{f}.json') if v[1]==arm]
    assert old==values
   if tag==0:assert u['d2']['D0']==reg
   records.append(dict(fold=f,variant=tag,model=sig(reg),rows=len(values),checks=count,training=sig(names(S)),excluded=sig(names({f}))))
   u['d2'][arm]=reg
   for i in np.where(fold==f)[0]:
    r=a[i];b=bands[i];xx=X[i];model=base[str(f)];pr=u['prices'][b];rho=pr['rho'];charge=np.array(pr['charge'],'f')
    use=[0.,0.,0.] if tag=='D0' else prices[S][b]['fees']
    k,path=route(xx,model,u,b,arm)
    key=dict(band=b,fold=f,key=r['key'],anchor=r['anchor'])
    checks=Counter(v[3] for v in path if v[2]=='CHECK')
    first=pr['fees'][0];reprice=sum(n*use[h] for h,n in checks.items());actual=sum(n*pr['fees'][h] for h,n in checks.items())
    picks.append(dict(**key,variant=tag,k=k,L=int(r['L']),N=int(N[i,k-1]),N3=int(N[i,2]),ns=round(T[i,k-1]*1e9),ns3=round(T[i,2]*1e9),
       continue1=checks[1],continue2=checks[2],last=path[-1][0],initial_ns=round(first*1e9),priced_ns=round(reprice*1e9),actual_cost_model_ns=round(actual*1e9),path=json.dumps(path,separators=(',',':'))))
    if tag not in ('D','D0'):continue
    # For each held-out row recompute realized counterfactual utility under its own downstream policy, not an oracle.
    V={};reached={act[0] for act in path}
    for m in range(14,0,-1):
     q=calibrated(predict(xx,model['heads'],m),*np.asarray(u['cal'][b][m-1],'f'))
     x,scores=features(q,charge,m);lock=m+int(scores.argmax())
     mu,sd,w,intercept=[np.asarray(t,'f') for t in reg[m-1]]
     g=((x-mu)/sd).clip(-12,12)@w+intercept
     op,arg=choose_action(arm,m,scores,{1:g[0],2:g[1]})
     v0=N[i,lock-1]-rho*T[i,lock-1]
     V[m]=v0 if op=='LOCK' else V[m+arg]-rho*use[arg]
     if m in reached:assert [m,lock,op,arg] in path
     for step in [1,2]:
      if m+step>=15:continue
      raw=V[m+step]-v0
      detail.append(dict(**key,variant=tag,m=m,b=step,k_lock=lock,reached=int(m in reached),chosen=int(op=='CHECK' and arg==step and m in reached),
         rho=rho,fee_us=use[step]*1e6,pred_net=float(g[step-1]),realized_without_current_fee=raw,realized_net=raw-rho*use[step],
         U_lock=v0,U_next=V[m+step],V=V[m]))
    assert abs(V[1]-(N[i,k-1]-rho*(T[i,k-1]+reprice)))<1e-8
 table(pub/'refits.csv',records);table(pub/'paths.csv',picks);table(pub/'net_check.csv',detail)
 assert len(detail)==246*25*2
 for tag in ['D','D0']:
  for b in BANDS:
   for m in range(1,14):
    for step in [1,2]:
     if m+step>=15:continue
     vals=[t for t in detail if t['variant']==tag and t['band']==b and t['m']==m and t['b']==step]
     seen=[t for t in vals if t['reached']]
     sv.append(dict(band=b,variant=tag,m=m,b=step,n=len(vals),reached=len(seen),picked=sum(t['chosen'] for t in seen),
      pred_mean=st.mean(t['pred_net'] for t in vals),pred_max=max(t['pred_net'] for t in vals),
      realized_mean=st.mean(t['realized_net'] for t in vals),realized_positive=sum(t['realized_net']>0 for t in vals),
      mean_fee_us=st.mean(t['fee_us'] for t in vals)))
 table(pub/'net_summary.csv',sv)
def once():
 rows1=[];calibr=[];depth=[]
 for b in BANDS:
  for m in (1,2,3):
   vals=[];hit=[]
   for i in np.where(bands==b)[0]:
    r=a[i];f=str(r['fold']);u=models[f]
    pr=u['prices'][b];observed=X[i,:m]
    p=predict(observed,base[f]['heads'],m);q=calibrated(p,*np.asarray(u['cal'][b][m-1],'f'))
    v=(1+q.cumsum()-np.asarray(pr['charge'],'f'))[m-1:]
    k=m+int(v.argmax())
    vals.append(q);hit.append(ys[i])
    rows1.append(dict(band=b,fold=f,key=r['key'],anchor=r['anchor'],variant=f'S{m}',k=k,L=int(r['L']),N=int(N[i,k-1]),N3=int(N[i,2]),
      ns=round(T[i,k-1]*1e9),ns3=round(T[i,2]*1e9),**{'add'+str(j):int(k>=j and r['L']>=j) for j in range(4,9)}))
   for j in range(4,9):
    x=np.array(vals)[:,j-1].astype(float);y=np.array(hit)[:,j-1].astype(int)
    freq=y.mean();pos=int(y.sum());n=len(y)
    auc=(rankdata(x)[y==1].sum()-pos*(pos+1)/2)/(pos*(n-pos)) if 0<pos<n else None
    top=np.argsort(-x,kind='stable')[:int(np.ceil(n/4))]
    calibr.append(dict(band=b,variant=f'S{m}',j=j,n=n,actual=pos,freq=freq,mean=x.mean(),Brier=np.mean((x-y)**2),
         null_Brier=freq*(1-freq),AUROC=auc,top_quartile=float(y[top].mean()),attempted=sum(t['k']>=j for t in rows1 if t['variant']==f'S{m}' and t['band']==b),
         delivered=sum(t['add'+str(j)] for t in rows1 if t['variant']==f'S{m}' and t['band']==b)))
 table(pub/'single_paths.csv',rows1);table(pub/'single_quality.csv',calibr)
if __name__=='__main__':
 import summarize7
 torch.set_num_threads(1)
 once();refit();summarize7.run(pub)
 put(out/'ops/cpu.json',dict(sha=sha(Z/'models.json'),script=sha(__file__),end=time.time()))

