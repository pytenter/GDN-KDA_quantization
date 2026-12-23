"""Weighted out-of-fold selection followed by paired question resampling. No estimator tuning."""
import os
for var in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):os.environ[var]='1'
import numpy as np
from windows import *
import gzip,json,hashlib
R=10000;se=446
keys=list(P);cards=[(d,b) for b in ('8K','32K')for d in ('0','1')]
groups=[(e,b)for e in ('low','high')for b in ('8K','32K')]
def idx(**terms):
 return np.array([i for i,k in enumerate(keys) if all(P[k][z]==str(a) for z,a in terms.items())],dtype=int)
fold=np.array([int(P[k]['fold'])for k in keys]);gg=[idx(entropy=e,context=b)for e,b in groups]
scopes={'all':[idx(gpu=d,context=b)for d,b in cards]}
scopes.update({e:[idx(gpu=d,context=b,entropy=e) for d,b in cards] for e in ('low','high')})
scopes.update({b:[idx(gpu=d,context=b)for d in '01']for b in ('8K','32K')})
scopes.update({e+'_'+b:[idx(gpu=d,context=b,entropy=e)for d in '01']for e,b in groups})
scopes.update({'GPU'+d+'_'+b:[idx(gpu=d,context=b)]for d,b in cards})
scopes.update({'GPU'+d:[idx(gpu=d,context=b)for b in ('8K','32K')]for d in '01'})
def read_draws():
 with gzip.open(root/'tables/draws.csv.gz','rt',newline='') as f:
  reader=csv.reader(f)
  assert next(reader)==['keep',*keys]
  a=np.asarray(list(reader),dtype='uint8')
 meta=json.loads((root/'tables/draws.json').read_bytes())
 assert hashlib.sha256(a[:,1:].tobytes()).hexdigest()==meta['sha256']=='d92c8593ce6debee4e434b6092ea3ac213066c0b7ddaa1742d23f73dc1ef389c'
 assert np.array_equal(eligible(a[:,1:]),a[:,0]) and a[:,0].sum()==10000
 return np.vstack([np.ones(32),a[a[:,0]==1,1:]])
def bootstrap():
 rng=np.random.default_rng(se);draws=[];nd=R
 while nd:
  w=np.zeros((nd,32),dtype=np.uint8)
  for e,b in groups:
   for d in '01':
    t=idx(entropy=e,context=b,gpu=d)
    z=rng.integers(0,len(t),size=(nd,len(t)))
    for i,j in enumerate(t):w[:,j]=(z==i).sum(1)
  draws.append(w)
  valid=eligible(w)
  nd-=int(valid.sum())
 raw=np.concatenate(draws); valid=eligible(raw); W=raw[valid]
 assert W.shape==(R,32)
 with gzip.open(root/'tables/draws.csv.gz','wt',newline='') as f:
  writer=csv.writer(f)
  writer.writerow(['keep',*keys])
  writer.writerows(np.column_stack([valid,raw]).tolist())
 (root/'tables/draws.json').write_text(json.dumps(dict(seed=se,algorithm='numpy.default_rng/PCG64, top-up invalid draws',numpy=np.__version__,total=len(raw),discarded=int((~valid).sum()),kept=R,invalid_row_indices=np.where(~valid)[0].tolist(),keys=keys,sha256=hashlib.sha256(raw.tobytes()).hexdigest())),encoding='utf8')
 return np.vstack([np.ones(32),W])
def eligible(w):
 return np.logical_and.reduce([(w[:,g[fold[g]!=f]].sum(1)>0)for g in gg for f in range(4)])
def make(x):
 return np.array([float(x[a]or 0) for a in ('decode_tokens','decode_seconds','tokens','seconds','rounds','proposed','accepted','decisions','reads','sync_ns','round_sum_s','ttft')+tuple('k'+str(j)for j in range(1,16))])
def fixed(i):
 q=P[keys[i]]
 return sorted(int(q[k]) for k in ('first_fixed_k','candidate_k_a','candidate_k_b','candidate_k_c'))
def stats(z):
 n,d,a,s,r,k,L,dec,reads,ns,wall,tt,*h=z
 st=dict(decode_tokens=int(n),decode_s=d,output=int(a),seconds=s,decode_tps=n/d,e2e_tps=a/s,ttft_sum=tt)
 extra=dict(rounds=int(r),mean_k=k/r,mean_L=L/r,N_per_round=n/r,ms_per_round=d*1000/r,sched_ms_per_round=wall*1000/r,reads_per_1k=reads*1e3/n,verify_per_1k=r*1e3/n,decisions_per_round=dec/r,read_wait_ms_per_round=ns*1e-6/r,**{'ge'+str(j)+'_pct':sum(h[j-1:])*100/r for j in (4,6,8)},**{'k'+str(j):int(t) for j,t in enumerate(h,1)}) if r else {a:''for a in 'rounds mean_k mean_L N_per_round ms_per_round sched_ms_per_round reads_per_1k verify_per_1k decisions_per_round read_wait_ms_per_round ge4_pct ge6_pct ge8_pct'.split()+['k'+str(j)for j in range(1,16)]}
 st.update(extra);return st
def fit(table,W,label,choices,wide=False):
 n=len(W)
 C=np.empty((n,32),int)
 for (e,b),g in zip(groups,gg):
  ks=list(range(1,16)) if wide else fixed(g[0])
  Z=np.array([[table[i,'fixed'+str(k)] for k in ks]for i in g])
  for f in range(4):
   train=fold[g]!=f;test=g[~train]
   weight=W[:,g[train]]
   nt=weight@Z[train,:,0];dt=weight@Z[train,:,1]
   assert len(test)==2 and np.all(dt>0)
   rates=nt/dt;win=np.argmax(rates,axis=1)
   C[:,test]=np.array(ks)[win,None]
   for j,k in enumerate(ks):
    choices.append(dict(**label,entropy=e,context=b,fold=f,baseline='CV15'if wide else 'CV4',heldout='|'.join(keys[i] for i in test),train='|'.join(keys[i]for i in g[train]),k=k,train_tokens=int(nt[0,j]),train_seconds=dt[0,j],train_rate=rates[0,j],chosen=int(win[0]==j),bootstrap_selected=int((win[1:]==j).sum())))
 return C
def geometric(a):
 return np.exp(np.log(a).mean(axis=0))
def calc(model,weights,sched=False):
 dest=root/'tables'/model
 raw=list(read(dest/'windows.csv'))
 choices=[];assign=[];pairs=[];rates=[];scores=[];basefixed=[]
 for cap in [512,1024,2048,4096]:
  label=dict(model=model,cap=cap)
  table={(keys.index(r['key']),r['method']):make(r)for r in raw if int(r['cap'])==cap}
  if sched and cap<4096:
   for (i,m),v in table.items():
    if m!='ar' and v[2]==cap and int(P[keys[i]]['max_new_tokens'])>cap and next(x['origin'] for x in raw if x['key']==keys[i] and x['method']==m and int(x['cap'])==cap)=='cut':
     v[1]=v[10];v[3]=v[11]+v[10]
  used={}
  for (e,b),g in zip(groups,gg):
   for k in range(1,16):
    t=np.array([table[i,'fixed'+str(k)]for i in g])
    z=np.array([table[i,'linear11']for i in g])
    basefixed.append(dict(**label,entropy=e,context=b,k=k,n=len(g),in_four=int(k in fixed(g[0])),**stats(t.sum(0)),M1_over_fixed_decode_pct=100*(geometric([(a[:,0].sum()/a[:,1].sum())/(v[:,0].sum()/v[:,1].sum()) for a,v in [(z[[P[keys[i]]['gpu']==d for i in g]],t[[P[keys[i]]['gpu']==d for i in g]])for d in '01']])-1)))
  const={'M1':'linear11','SVIP':'svip-tuned','DV':'dv','SpecDec++':'specpp','Utility-V3':'v3'}
  if model=='4B':const['M2']='linearM211'
  const.update({'Fixed-'+str(k):'fixed'+str(k) for k in range(1,16)})
  if model=='4B' or cap==4096:const['A1']='ar'
  for lab,meth in const.items():used[lab]=np.array([table[j,meth]for j in range(32)])
  used['S-fast']=np.array([table[i,'svip-h16' if P[keys[i]]['context']=='8K' else 'svip-h24']for i in range(32)])
  cols={'First':np.tile(np.array([int(P[k]['first_fixed_k'])for k in keys]),(len(weights),1)),'CV4':fit(table,weights,label,choices)}
  cols['CV15']=fit(table,weights,label,choices,True)
  buf=np.zeros((32,16,len(table[0,'linear11'])))
  for (i,m),y in table.items():
   if m.startswith('fixed'):buf[i,int(m[5:])]=y
  for lab,C in cols.items():
   used[lab]=buf[np.arange(32),C[0]]
   for i,k in enumerate(keys):assign.append(dict(**label,key=k,baseline=lab,k=C[0,i]))
  for m in list(used)[1:]:
   for i,key in enumerate(keys):
    v,a=used['M1'][i],used[m][i]
    assert v[0]==a[0] and v[2]==a[2] and v[0]>0
    pairs.append(dict(**label,key=key,context=P[key]['context'],gpu=P[key]['gpu'],entropy=P[key]['entropy'],fold=fold[i],reference=m,selected_k=cols[m][0,i] if m in cols else '',decode_ratio=a[1]/v[1],e2e_ratio=a[3]/v[3],decode_delta_ms=1000*(v[1]-a[1]),e2e_delta_ms=1000*(v[3]-a[3]),M1_decode_tps=v[0]/v[1],ref_decode_tps=a[0]/a[1],decode_wtl='WTL'[1+int(v[1]>a[1])-int(v[1]<a[1])],e2e_wtl='WTL'[1+int(v[3]>a[3])-int(v[3]<a[3])]))
  cells={}
  for pieces in scopes.values():
   for g in pieces:
    if tuple(g)in cells:continue
    by={}
    for m,Y in used.items():
     sums=weights[:,g]@Y[g,:4] if m not in ('CV4','CV15') else sum(weights[:,i,None]*buf[i,cols[m][:,i],:4]for i in g)
     assert np.allclose(sums[0],Y[g,:4].sum(0))
     by[m]=np.stack([sums[:,0]/sums[:,1],sums[:,2]/sums[:,3]])
    cells[tuple(g)]=by
  for scope,pieces in scopes.items():
   t=np.concatenate(pieces)
   for m,Y in used.items():
    z=Y[t].sum(axis=0)
    rates.append(dict(**label,scope=scope,method=m,n=len(t),**stats(z),ttft_mean=z[11]/len(t)))
    if m=='M1':continue
    def decomp(g):
     a=used['M1'][g].sum(axis=0);b=Y[g].sum(axis=0)
     return [a[0]/a[4]/(b[0]/b[4]),a[1]/a[4]/(b[1]/b[4])]
    if m!='A1':
     dn,dt=geometric([decomp(g) for g in pieces])
    else:dn=dt=None
    ratio=geometric([cells[tuple(g)]['M1']/cells[tuple(g)][m]for g in pieces])
    if dn is not None:assert abs(ratio[0,0]-dn/dt)<1e-10
    for j,metric in enumerate(('decode','e2e')):
     base=100*(ratio[j]-1);lo,hi=np.quantile(base[1:],[.025,.975])
     dif=Y[t,j*2+1]-used['M1'][t,j*2+1]
     scores.append(dict(**label,scope=scope,reference=m,metric=metric,n=len(t),gain_pct=base[0],lo95=lo,hi95=hi,wins=int((dif>0).sum()),ties=int((dif==0).sum()),losses=int((dif<0).sum()),delivery_ratio=dn if j==0 and dn is not None else '',round_ms_ratio=dt if j==0 and dt is not None else ''))

  print(model,cap,'scope=all',[(x['reference'],round(float(x['gain_pct']),3))for x in scores if x['cap']==cap and x['scope']=='all' and x['metric']=='decode'])
 out=dest/'common_clock' if sched else dest
 for name,a in [('selection',choices),('assignment',assign),('paired',pairs),('rates',rates),('comparisons',scores),('native',basefixed)]:save(out/(name+'.csv'),a)
if __name__=='__main__':
 W=read_draws()
 for m in sys.argv[1:]or ['4B','9B']:
  calc(m,W)
  if m=='4B':calc(m,W,True)
