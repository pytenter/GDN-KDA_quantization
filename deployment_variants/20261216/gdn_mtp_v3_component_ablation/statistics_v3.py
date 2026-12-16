from matrix import *
from scipy.stats import norm
from collections import defaultdict
@lru_cache(160)
def loadr(name,j=-1):
 with np.load(u/f'panel{j}'/(name+'.npz')) as a:return {k:a[k] for k in a}
def by(r,g):return subset(r,G[r['i']]==g)
def agg(i,n,t):
 names,ix=np.unique(ID[i],return_inverse=True)
 return np.bincount(ix,n),np.bincount(ix,t)
@lru_cache(4)
def weights(n):
 return np.random.default_rng(162026).multinomial(n,np.full(n,1/n),size=10000).astype(float)
def paired(n,t,n0,t0):
 W=weights(len(n));av=n/t;bv=n0/t0;r=rate(n,t)/rate(n0,t0)
 samp=(W@n)/(W@t)/((W@n0)/(W@t0))
 p=min(1.,2*(1+min((samp<=1).sum(),(samp>=1).sum()))/(len(samp)+1))
 return dict(ratio=r,lo=np.quantile(samp,.025),hi=np.quantile(samp,.975),one_sided=np.quantile(samp,.05),p=p,win=(av>bv).mean(),median=np.median(av/bv),ties=(av==bv).mean(),sd=np.std(samp),prompts=len(n))
def statpack():
 ranktab=csvin(u/"ranking.csv"); rules=read(u/"rules-1.json"); rows=[];details=[];quant=[];attr=[];hist=[];clocks=[];breaks=[]
 bases=np.load(u/'baseline.npz')
 for g in GG:
  ix=I(g);i=ix
  def totals(name):
   if name.startswith('P'):r=by(loadr(name),g)
   else:return agg(i,bases[name][i,1],bases[name][i,2])
   assert np.array_equal(i,r['i'])
   return agg(i,r['n'],r['t'])
  def pair(a,b,primary=False):
   x=totals(a);y=totals(b);d=paired(*x,*y)
   rows.append(dict(group=g,A=a,B=b,primary=primary,**d))
   for key,n,t,n0,t0 in zip(np.unique(ID[ix]),*x,*y):
    details.append(dict(group=g,A=a,B=b,id=key,n=n,t=t,n0=n0,t0=t0,ratio=(n/t)/(n0/t0)))
  for form in ['refit','frozen']:
   ids=['P3_'+form+'_A'+k for k in ['00','01','10','11']]
   for a,b in [(1,0),(2,0),(3,2),(3,1)]:pair(ids[a],ids[b],form=='refit')
   nn=[totals(k) for k in ids];W=weights(64);r=np.array([rate(n,t) for n,t in nn]);sgn=np.array([1,-1,-1,1]);b=sgn@np.stack([(W@n)/(W@t) for n,t in nn])
   deltas=sgn@np.stack([n/t for n,t in nn])
   rows.append(dict(group=g,A='interaction_'+form,B='difference-in-differences',primary=form=='refit',unit='tok/s',ratio=sgn@r,lo=np.quantile(b,.025),hi=np.quantile(b,.975),win=(deltas>0).mean(),median=np.median(deltas),p=min(1.,(min((b<=0).sum(),(b>=0).sum())+1)*2/10001)))
  for a,b in [(4,14),(14,13),(15,14),(16,14),(3,4),(10,3),(14,3),(3,17),(4,17),(14,17)]:
   pair('P4_S'+str(a),'P4_S'+str(b),a in [4,14,15,16] and b in [13,14])
  for pref,options,b in [('P1_',[f+'_S3' for f in FEATS],'F12_S3'),('P2_S3_', ['C0','C1','C2','C3','C4','C5','C6','C8'],'C9'),('P10_',['A','B'],'C'),('P10_',['A'],'B'),('P9_',['A_U3'],'B_U3')]:
   for a in options:pair(pref+a,pref+b)
  for a in ['P9_A_U3','P9_B_U3','P10_A','P10_B']:
   for b in ['V3','svip-opt','dloop-full','v2','P2_S3_C0']:pair(a,b)
  for fam in ['A','B']:
   for each in ['U1','U2','U4','U5' if g==g32 else 'U6']:pair(f'P9_{fam}_{each}',f'P9_{fam}_U3')
   for cap in [7,9,11,13]:pair(f'P6_{fam}_1_{cap}_1',f'P6_{fam}_1_15_1')
  # Cost profiles
  for f in range(4):
   d=price(g,15^(1<<f),-1)
   for depth,c0,c1 in zip(z,d['c'],d['linear']):
    hist.append(dict(group=g,fold=f,k=depth,ms=1000*c0,linear_ms=1000*c1,increment_ms=1000*(c0-d['c'][depth-2]) if depth>1 else None,threshold=d['rho']*np.diff(d['linear'])[0],rho=d['rho'],fixed=d['depth']))
  # Exposure and accounting. No overlapping losses are summed.
  oracle=rate(bases['Oracle'][ix,1],bases['Oracle'][ix,2]);fixed=max(rate(Y[ix,k],T[ix,k]) for k in range(15))
  for name in ['P10_A','P10_B','P10_C','P4_S3','P4_S4','P4_S10','P4_S14','P9_A_U3','P9_B_U3']:
   r=by(loadr(name),g);k=r['k'];l=L[ix];p=r['path'];stop=((p!=0)*np.arange(16)).max(1);cf=X[ix,0,0];finalcf=X[ix,stop-1,0]
   expected=[];bias=[];loss=[];opt1=bases['Oracle'][ix,0].astype(int)
   for t,f,m,d in zip(ix,F[ix],stop,k):
    b=15^(1<<int(f));pr=price(g,b,-1)
    if name=='P10_C':pt=old['P'][t,m-1]
    else:
     if name.startswith('P9'):feat=select(ranktab,b,name[3]).feat
     else:feat=rules[name]['feat']
     pt=pred(feat,b)[t,m-1]
    expected.append(1+pt[:d].sum())
    bias.append(pr['c'][d-1]-T[t,d-1])
    loss.append((Y[t]-pr['rho']*T[t]).max()-(Y[t,d-1]-pr['rho']*T[t,d-1]))
   for axis,labels in [('all',np.zeros(len(ix))),('L',np.digitize(l,[1,3,5,8,12])),('first_p',np.digitize(cf,[.5,.8,.95,.99])),('decision_p',np.digitize(finalcf,[.5,.8,.95,.99])),('k',k)]:
    for value in np.unique(labels):
     ok=labels==value;n=ok.sum();s=subset(r,ok);stats=metrics(s)
     opc=rate(bases['Oracle'][ix[ok],1],bases['Oracle'][ix[ok],2])
     attr.append(dict(group=g,method=name,by=axis,bin=int(value),**stats,early_rate=(l>k)[ok].mean(),unneeded_after_error=np.maximum(k-l-1,0)[ok].mean(),locked_excess=(k-np.maximum(l,stop)).clip(0)[ok].mean(),long_lost=(np.maximum(l-k,0)*(l>=8))[ok].mean(),price_bias_us=np.array(bias)[ok].mean()*1e6,price_MAE_us=np.abs(bias)[ok].mean()*1e6,pred_MAE=abs(np.array(expected)-r['n'])[ok].mean(),regret_tokens=np.array(loss)[ok].mean(),oracle_depth=opt1[ok].mean(),oracle_tps=opc,gap=opc-stats['tok_s'],recovered=(stats['tok_s']-fixed)/(oracle-fixed) if axis=='all' else None))
  # Fixed paths have an analytic break-even as a function of per-check fee.
  for a,b in [('S3','S4'),('S10','S3'),('D2','S3'),('S4','V3'),('A','B'),('A','V3')]:
   data=[]
   for k0 in [a,b]:
    r=by(loadr('P7_'+k0+'_fixed_0'),g)
    data.append(np.array([r['t'].sum()*1e6,(r['path']!=0).sum()])/r['n'].sum())
   intercept,slope=data[0]-data[1]
   breaks.append(dict(group=g,a=a,b=b,break_even_us=-intercept/slope if slope else None,us_per_token_difference_at_zero=intercept,checks_per_token_difference=slope))
  # Historical timings, request as cluster. Power for true ratio 1, one-sided 5%, 80% power.
  req=[r for r in csvin(inp/'requests.csv') if r['group']==g]
  def datareq(name):
   a=[r for r in req if r['method']==name]
   return agg_archive(a)
  for a,b in [('forced','v3'),('period','v3'),('v3','dloop-full')]:
   d=paired(*datareq(a),*datareq(b));quant.append(dict(group=g,A=a,B=b,mode='historical online',**d))
  for a,b in [('P9_A_U3','P9_B_U3'),('P10_A','P10_B')]:
   quant.append(dict(group=g,A=a,B=b,mode='offline dev',**paired(*totals(a),*totals(b))))
  cc=H[ix].std(2)/T[ix]
  clocks.append(dict(group=g,median_cv=np.median(cc),p95_cv=np.quantile(cc,.95),max_cv=cc.max(),exact_3=len(cc)*15))
 primary=sorted([r for r in rows if r['primary']],key=lambda r:r['p'])
 assert len(primary)==18
 last=0.
 for j,r in enumerate(primary):
  last=max(last,min(1.,(len(primary)-j)*r['p']));r['p_holm']=last
 for r in quant:r['approx_n']=int(np.ceil(r['prompts']*((norm.ppf(.95)+norm.ppf(.8))*r['sd']/r['ratio']/abs(np.log(.99)))**2))
 csvout(w/'paired.csv',rows);csvout(w/'paired_prompts.csv',details);csvout(w/'power.csv',quant)
 csvout(w/'09_attribution.csv',attr);csvout(w/'marginal_cost.csv',hist);csvout(w/'break_even.csv',breaks);csvout(w/'clock_quality.csv',clocks)
def agg_archive(a):
 keys=sorted(set(r['key'] for r in a));assert len(keys)==96
 return tuple(np.array([sum(float(r[c]) for r in a if r['key']==k) for k in keys]) for c in ('decode_tokens','decode_seconds'))
if __name__=='__main__':statpack()
