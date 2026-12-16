from shortlist import *
import time
costus=[0,10,25,50,75,100,150,200,300,500,1000]
def frozen(step='action',lock=True,j=-1):
 a=np.zeros((N,16),dtype=int);a[:,1:15]=old[step][:,1:]
 if not lock:
  for m in range(1,14):a[:,m]=np.where(a[:,m]>0,m,a[:,m])
  a[:,14]=np.where(a[:,14]==15,-1,14)
 return ledger(Rule(),choose_price('all',15,-1),np.arange(N),a,j)
def subset(r,ix):return {k:v[ix] for k,v in r.items()}
def metrics(r):
 i=r['i'];k=r['k'];p=r['path'];a=np.minimum(k,L[i]);calls=(p!=0).sum(1);last=((p!=0)*np.arange(16)).max(1)
 m=(p!=0).argmax(1);trans=(calls-1).clip(0);t=r['t'];n=r['n']
 return dict(prefixes=len(i),prompts=len(set(ID[i])),tok_s=rate(n,t),total_n=n.sum(),total_s=t.sum(),ms=t.mean()*1000,depth=k.mean(),accepted=a.mean(),committed=n.mean(),invalid=(k-a).mean(),missed=(L[i]-a).mean(),checks=calls.mean(),readbacks=calls.mean(),interval=(last-m).sum()/max(trans.sum(),1),control_us=r['ctrl'].mean()*1e6,split_us=r['seg'].mean()*1e6,lock_ahead=((last<k)&(p.max(1)>0)).mean(),k12_pct=100*(k<=2).mean(),deep_pct=100*(k>7).mean(),miss_long=np.maximum(L[i]-k,0)[L[i]>=8].sum()/max((L[i]>=8).sum(),1))
def calmetric(code,g):
 a=I(g);y=truth[a,None,:].astype(float)
 p=np.stack([pred(code,15^(1<<int(f)))[ix] for f,ix in zip(F[a],a)]).astype(float).clip(1e-6,1-1e-6)
 loss=-y*np.log(p)-(1-y)*np.log1p(-p)
 ece=np.abs(np.bincount((p*10).astype(int).ravel(),(p-y).ravel())).sum()/p.size
 errors=[]
 for f in range(4):
  ii=F[a]==f;d=price(g,15^(1<<f),-1);n=Y[a[ii]];t=T[a[ii]]
  for m in range(1,15):
   kk=(1+p[ii,m-1].cumsum(1)-d['rho']*(d['c']+d['delta'][m,1:]))[:,m-1:].argmax(1)
   refk=(n-d['rho']*(t+d['delta'][m,1:]))[:,m-1:].argmax(1)
   errors.extend(abs(kk-refk))
 return dict(dim1=dim(code,1),dim14=dim(code,14),BCE=loss.mean(),Brier=((p-y)**2).mean(),ECE=ece,length_MAE=abs(p.sum(2)-L[a,None]).mean(),depth_MAE=np.mean(errors))
def getq(s):return Rule(['S'+str(i) for i in range(13)][s] if s<13 else 'D'+str(s-12))
def frozen_refit(g,b,j,h):
 # Different fee/rate, historical first-stage signal and second-stage architecture.
 f=15^b;f=f.bit_length()-1;ref=spec(g,f);q=Rule(ref['kind'],ref['model'].split('-')[1],fee=h)
 pr=choose_price(g,b,j);i=I(g,b);te=I(g,1<<f)
 pp=np.load(inp/f'{g}-o{f}.npz')['p'];params={}
 policy(q,pr,i,pp[i],params,True,j)
 a=policy(q,pr,te,pp[te],params)
 return ledger(q,pr,te,a,j),params
def fixed(j):
 out=[]
 for g in GG:
  for f in range(4):
   b=15^(1<<f);i=I(g,1<<f);k=np.full(len(i),price(g,b,j)['depth'])
   out.append(dict(i=i,k=k,n=pick(Y[i],k),t=pick((T if j<0 else H[:,:,j])[i],k),ctrl=k*0.,seg=k*0.,path=np.zeros((len(k),16),'b')))
 return combine(out)
def search(j):
 import itertools
 paths=u/f'panel{j}';paths.mkdir(exist_ok=True)
 rows=[];rules={};saved={};cal={}
 ranking=csvin(w/f'ranking_clock{j}.csv')
 def best(fam,b=15,g='all'):return select(ranking,b,fam,g,j)
 def nested(fam,modify=lambda q:q,how='U3'):
  results=[];names=[]
  for f in range(4):
   b=15^(1<<f)
   for g in GG:
    q=modify(best(fam,b,g if how=='U1' else 'all'));names.append(label(q))
    srcg=g if how not in ['U5','U6'] else g8 if how=='U5' else g32
    if how in ['U1','U2','U5','U6']:q=replace(q,groupfit=True)
    obj=fit(q,srcg if how!='U4' else 'all',b,j)
    # Transfer both models and source price. Actual destination ledger stays local.
    r=evaluate(obj,I(g,1<<f),choose_price('all',b,j))
    if how in ['U5','U6'] and srcg==g:continue
    results.append(r)
  return combine(results)
 def add(phase,name,q=None,r=None,**kw):
  if r is None:r=oof(q,15,j)
  ref=phase+'_'+name
  assert ref not in saved
  saved[ref]=r;dest=paths/(ref+'.npz')
  np.savez_compressed(dest,**r)
  if q:rules[ref]=asdict(q)
  for g in GG:
   ii=(G[r['i']]==g)
   if not ii.any():continue
   s=subset(r,ii);d=dict(phase=phase,method=name,group=g,clock=j,**metrics(s))
   if q:d.update(rule=label(q),parameters=params(q),predictors=1+int(q.heads() and q.mode[0]=='D'))
   if phase=='P1' and j==-1:
    if (q.feat,g) not in cal:cal[q.feat,g]=calmetric(q.feat,g)
    d.update(cal[q.feat,g])
   d.update(kw);rows.append(d)
  return r
 v3=add('P4','S17',r=frozen(j=j),predictors=2)
 if j==-1:
  b0=np.load(u/'baseline.npz')
  for name,step in [('V3','action'),('forced','forced'),('noearly','early')]:
   a=frozen(step);assert np.array_equal(a['k'],b0[name][:,0])
   np.testing.assert_allclose(a['t'],b0[name][:,2],atol=2e-8)
 for feat in FEATS:
  for mode in ('S3','S4','D2'):add('P1',feat+'_'+mode,Rule(mode,feat),feature=feat,mechanism=mode)
 for i in range(17):add('P4',f'S{i}',getq(i))
 for lock,adaptive in itertools.product([0,1],repeat=2):
  for kind in ['frozen','refit']:
   qq=Rule(lock=bool(lock),steps=(1,2) if adaptive else (1,))
   add('P3',f'{kind}_A{lock}{adaptive}',qq if kind=='refit' else None,None if kind=='refit' else frozen('action' if adaptive else 'forced',bool(lock),j),early=lock,adaptive=adaptive,fit_type=kind)
 for family in ['S3','S4','D2','selectedB']:
  for c in ['C9','C0','C1','C2','C3','C4','C5','C6','C8']:
   q=Rule(family,cost=c) if family!='selectedB' and c!='C0' else None
   rr=fixed(j) if c=='C0' else nested('B',lambda q:replace(q,cost=c)) if family=='selectedB' else None
   r=add('P2',family+'_'+c,q,rr,mechanism=family,cost=c)
   r0=saved['P2_'+family+'_C9']
   for row in rows[-2:]:
    i=I(row['group']);a0=subset(r0,i);a=subset(r,i)
    row.update(k_match=(a['k']==a0['k']).mean(),k_abs=abs(a['k']-a0['k']).mean(),k_delta=(a['k']-a0['k']).mean(),delta_checks=((a['path']!=0).sum()-(a0['path']!=0).sum())/len(i),delta_n=(a['n']-a0['n']).mean(),vs_full_pct=(row['tok_s']/rate(a0['n'],a0['t'])-1)*100)
 for d in ('D1','D2','D3','D4'):add('P5',d,Rule(d),sweep='head')
 for l in risks:add('P5',f'risk_{l}',d4(l),sweep='risk',risk=l)
 for st in stepsets:add('P5','step_'+''.join(map(str,st)),Rule(steps=st),sweep='steps')
 for family in ['A','B']:
  add('P10',family,best(family))
  for how in ['U1','U2','U3','U4','U5','U6']:
   add('P9',family+'_'+how,r=nested(family,how=how),family=family,sharing=how)
 add('P10','C',r=v3,predictors=2)
 for base in ['S3','S4','S10','D2','V3','A','B']:
  q=Rule(base) if base not in ('V3','A','B') else None
  origin=v3 if base=='V3' else saved['P9_'+base+'_U3'] if not q else oof(q,15,j)
  for h in costus:
   new=(origin['path']!=0).sum(1)*h*1e-6
   fixedr=dict(origin,t=origin['t']-origin['ctrl']+new,ctrl=new)
   add('P7',f'{base}_fixed_{h}',r=fixedr,policy=base,us=h,fit_type='fixed')
   if base=='V3':
    sp=[];pars={}
    for g in GG:
     for f in range(4):
      r,head=frozen_refit(g,15^(1<<f),j,h);sp.append(r);pars[g,f]=head
    with (u/'models'/f'v3_{j}_{h}.pkl').open('wb') as fh:pickle.dump(pars,fh)
    fresh=combine(sp)
   elif not q:fresh=nested(base,lambda q:replace(q,fee=h))
   elif q.heads():fresh=oof(replace(q,fee=h),15,j)
   else:fresh=fixedr
   add('P7',f'{base}_refit_{h}',r=fresh,policy=base,us=h,fit_type='refit')
 for fam,lo,cap,first in itertools.product(['A','B'],[1,2,3],[7,9,11,13,15],[1,2,3]):
  add('P6',f'{fam}_{lo}_{cap}_{first}',r=nested(fam,lambda q:replace(q,first=first,cap=cap,low=lo)),family=fam,Kmin=lo,Kmax=cap,first=first)
 csvout(u/f'matrix{j}.csv',rows);js(u/f'rules{j}.json',rules)
 print('Completed clock',j,len(rows),flush=True)
if __name__=='__main__':search(int(sys.argv[1]))
