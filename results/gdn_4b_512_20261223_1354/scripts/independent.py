"""Audit from raw sanitized receipts. No server/analysis code imports. Reselect folds by additive complements."""
import os
for v in ('MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):os.environ[v]='1'
import csv,math,json,gzip,hashlib,sys,itertools
import numpy as np
from pathlib import Path
base=Path(__file__).resolve().parents[1]
def rows(file):
 op=gzip.open if file.suffix=='.gz'else open
 with op(file,'rt',encoding='utf-8-sig')as f:yield from csv.DictReader(f)
def near(a,b,tol=2e-8):
 assert math.isclose(float(a),float(b),rel_tol=tol,abs_tol=tol),(a,b)
def key(x):return x['key'],x['method']
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
plan=base/'plan/GDN_4B_32_manifest.csv'
assert digest(plan)=='5e9bf3b44ffed37152b6ecb1ac1ffafb2ce4aa4c42637a536263b2c9d5621839'
M=list(rows(plan));B={x['key']:j for j,x in enumerate(M)}
G=[(e,c) for e in ('low','high')for c in ('8K','32K')]
layers=np.array([G.index((x['entropy'],x['context']))for x in M])
device=np.array([int(x['gpu'])for x in M]);F=np.array([int(x['fold'])for x in M])
cells=[np.where((layers==t)&(device==g))[0]for t in range(4) for g in range(2)]
assert len(B)==32 and all(set(F[ix])==set(range(4))for ix in cells)
D=json.loads((base/'tables/draws.json').read_text())
assert D['keys']==list(B)
with gzip.open(base/'tables/draws.csv.gz','rt',newline='') as f:
 reader=csv.reader(f)
 assert next(reader)==['keep',*B]
 sample=np.array(list(reader),dtype=np.uint8)
raw=sample[:,1:]
assert raw.shape==(D['total'],32)
assert hashlib.sha256(raw.tobytes()).hexdigest()==D['sha256']
assert np.all([np.all(raw[:,ix].sum(1)==4)for ix in cells])
valid=np.ones(len(raw),bool)
for c in range(4):
 for f in range(4):
  valid &= raw[:,(layers==c)&(F==f)].sum(1)<8
assert np.array_equal(valid,sample[:,0]) and valid.sum()==10000
# Independently regenerate the resamples, using indicator sums rather than saved choices.
rng=np.random.default_rng(446);at=0
while at<len(raw):
 n=10000-int(valid[:at].sum())
 for ix in cells:
  loc=rng.integers(low=0,high=4,size=(n,4))
  assert np.array_equal(raw[at:at+n,ix],np.eye(4,dtype=int)[loc].sum(1))
 at+=n
W=np.r_[np.ones((1,32)),raw[valid]]
allowed=[range(4,8),range(3,7),range(2,6),range(1,5)]
limits=[512,1024,2048,4096]
def rebuild(model):
 p=base/'data'/model
 Q={key(r):r for r in rows(p/'requests.csv')}
 if model=='4B':
  assert list(Q)==[key(r)for n in ('jobs_224.csv','jobs_512.csv') for r in rows(base/'plan'/n)]
  assert len(Q)==736
  ev=json.loads((p/'environment.json').read_text())
  for stage,x in ev['stages'].items():
   assert x['cap']==(96 if stage.startswith('qual')else 4096)
   deploy=base.parents[1]/'deployment_variants'/'20261223'/base.name
   for name in ('src/online3.py','launch512.py','jobs4.py','execute.sh'):
    assert x['sources'][name]==digest(deploy/name),name
   for name in ('binding32.json','binding512.json','fingerprint4.json'):
    assert x['sources'][name]==digest(p/name),name
   for name in ('plan/GDN_4B_32_manifest.csv','plan/jobs_512.csv','plan/controls_24.csv'):
    assert x['sources'][name]==digest(base/name),name
   assert x['physical']['ring_length']==32 and x['physical']['buffers']['temporal']['dtype']=='torch.float32'
   assert x['sglang']=='0.5.19' and x['gpu']=='NVIDIA GeForce RTX 4090'
  refs=list(rows(p/'equivalence.csv'));assert len(refs)==704
  assert all(all(r[z]=='True'for z in ('length_equal','ids_equal','sha_equal','stop_equal'))for r in refs)
  assert set(key(r)for r in refs)=={a for a in Q if a[1]!='ar'}
  for a,pack in itertools.groupby(rows(p/'packets.csv.gz'),key):
   pp=list(pack);x=Q[a]
   assert int(pp[0]['count'])==1 and pp[-1]['count']==x['output_tokens']
   near(pp[0]['elapsed'],x['ttft']);assert float(pp[-1]['elapsed'])<=float(x['seconds'])
   for t in limits:
    if int(x['output_tokens'])>=t:
     r=next(v for v in pp if int(v['count'])>=t)
     near(r['elapsed'],x['t'+str(t)]);assert x['n'+str(t)]==r['count']
 else:assert len(Q)==704
 A={};nr=0
 def include(a,r):
  x=Q[a];k,m=a;idx=B[k];target=Q[k,'ar']
  assert all(target[f]==x[f] for f in ['output_sha256','input_sha256','output_tokens','stop','first_tokens'])
  assert x['input_sha256']==M[idx]['input_sha256']and x['device']==M[idx]['gpu']
  assert int(x['output_tokens'])<=4096 and int(x['first_tokens'])==1
  if m!='ar':
   assert x['a1']=='equal'and x['ref_sha']==target['raw_sha']
   assert len(r)==int(x['rounds']) and int(x['verify_count'])==len(r)+int(x['non_emitting'])
   if r:
    assert all(v[0]>=v[1]>=v[2]-1>=0 for v in r)
    assert sum(v[2]for v in r)==int(x['output_tokens'])-1
    assert sum(v[3]for v in r)==int(x['wall_ns'])
    assert sum(v[4]for v in r)==int(x['reads'])
    assert sum(v[1]for v in r)==int(x['accepted'])
    if m.startswith('fixed'):assert set(v[0]for v in r)=={int(m[5:])}
  s=float(x['seconds']);t=float(x['ttft']);near(s-t,x['decode_seconds'])
  n=int(x['output_tokens'])
  if r:
   y=np.array(r,dtype='int64');cum=np.cumsum(y,axis=0)
  for ci,c in enumerate(limits):
   size=min(c,n)
   if m=='ar'and model=='9B'and n>c:continue
   u=int((np.searchsorted(cum[:,2],size-1)+1))if r else 0
   span=cum[u-1,3]*1e-9 if u else 0.
   if n<=c:d1=d2=s-t
   else:
    d1=float(x['t'+str(c)])-t if model=='4B'else span
    d2=span if r else d1
   h=np.bincount(y[:u,0],minlength=16)[1:] if r else [0]*15
   A[ci,idx,m]=np.array([size-1,d1,size,t+d1,d2,t+d2,u,*(cum[u-1,[0,1,4]]if u else [0,0,0]),*h],float)
 for a in Q:
  if a[1]=='ar':include(a,[])
 appeared=set()
 for a,rs in itertools.groupby(rows(p/'rounds.csv.gz'),key):
  assert a not in appeared;appeared.add(a)
  ys=[]
  for r in rs:
   k,L,N=int(r['k']),int(r['L']),int(r['N'])
   if model=='4B':assert int(r['verify_width'])==k+1 and int(r['graph'])==1 and int(r['draft_graph_steps'])==k-1
   ys.append([k,L,N,int(r['wall_ns']),int(r['decisions'])+int(r['extra_reads'])])
  nr+=len(ys);include(a,ys)
 assert appeared=={a for a in Q if a[1]!='ar'}
 z=0
 for r in rows(base/'tables'/model/'windows.csv'):
  z+=1
  q=A[limits.index(int(r['cap'])),B[r['key']],r['method']]
  for j,f in enumerate(('decode_tokens','decode_seconds','tokens','seconds','rounds','proposed','accepted','reads')+tuple('k'+str(l)for l in range(1,16))):
   near(r[f]or 0,q[j+(2 if j>=4 else 0)])
 assert z==len(A)
 return A,dict(requests=len(Q),unique_questions=len(B),matched=len(appeared),rounds=nr,window_rows=z)
def mask(scope):
 return np.array([scope in ('all',x['entropy'],x['context'],x['entropy']+'_'+x['context'],'GPU'+x['gpu'],'GPU'+x['gpu']+'_'+x['context'])for x in M])
def examine(model,A,alt=False):
 p=base/'tables'/model
 if alt:p=p/'common_clock'
 summary={f:list(rows(p/(f+'.csv')))for f in ('selection','rates','comparisons','assignment','paired','native')}
 checked=0
 for ci,c in enumerate(limits):
  cur={f:[q for q in rr if int(q['cap'])==c]for f,rr in summary.items()}
  # Test the identity of paired output counts on every row before cancelling them in ratios.
  cols=[0,4,2,5,*range(6,25)] if alt else [0,1,2,3,*range(6,25)]
  arr={(i,m):a[cols]for (l,i,m),a in A.items()if l==ci}
  for (i,m),u in arr.items():assert np.array_equal(u[[0,2]],arr[i,'linear11'][[0,2]])
  totals={};one={};K={}
  for id_,m in [('M1','linear11'),('SVIP','svip-tuned'),('A1','ar'),('M2','linearM211'),('DV','dv'),('SpecDec++','specpp'),('Utility-V3','v3')]:
   if all((i,m)in arr for i in range(32)):one[id_]=np.array([arr[i,m]for i in range(32)])
  for depth in range(1,16):one['Fixed-'+str(depth)]=np.array([arr[i,'fixed'+str(depth)] for i in range(32)])
  one['S-fast']=np.array([arr[i,'svip-h'+('24' if layers[i]%2 else '16')]for i in range(32)])
  for side in ['First','CV4','CV15']:
   T=np.zeros((len(W),32,2))
   v=np.zeros((32,23))
   for l in range(4):
    qidx=np.flatnonzero(layers==l)
    ks=np.array(list(range(1,16)) if side=='CV15'else list(allowed[l]))
    # Within a fold-training subset all depths delivered the same number of tokens.
    # Choosing the smallest sum of decode times must give the same k as maximizing throughput.
    grid=np.array([[arr[i,'fixed'+str(k)]for k in ks]for i in qidx])
    const=W[:,qidx]@grid[:,:,1]
    for f in range(4):
     take=F[qidx]==f
     d=const-W[:,qidx[take]]@grid[take,:,1]
     choice=d.argmin(axis=1) if side!='First' else np.full(len(W),list(ks).index(int(M[qidx[0]]['first_fixed_k'])))
     if side!='First':
      lines=[r for r in cur['selection']if r['baseline']==side and (r['entropy'],r['context'])==G[l]and int(r['fold'])==f]
      assert len(lines)==len(ks)
      for r in lines:
       j=list(ks).index(int(r['k']))
       near(r['train_seconds'],d[0,j])
       near(r['train_rate'],grid[~take,j,0].sum()/d[0,j])
       assert int(r['chosen'])==int(j==choice[0]) and int(r['bootstrap_selected'])==np.sum(choice[1:]==j)
     for local in np.where(take)[0]:
      i=qidx[local]
      v[i]=grid[local,choice[0]];K[side,i]=int(ks[choice[0]])
      T[:,i,0]=grid[local,choice,1];T[:,i,1]=grid[local,choice,3]
   one[side]=v;totals[side]=T
  for r in cur['assignment']:assert K[r['baseline'],B[r['key']]]==int(r['k'])
  for r in cur['paired']:
   i=B[r['key']];x=one[r['reference']][i];m=one['M1'][i]
   for f,j in (('decode',1),('e2e',3)):
    near(r[f+'_ratio'],x[j]/m[j]);assert r[f+'_wtl']==('W'if m[j]<x[j]else 'L'if m[j]>x[j]else 'T')
  for r in cur['rates']+cur['native']:
   if 'scope'in r:z=one[r['method']][mask(r['scope'])].sum(0)
   else:z=sum(arr[i,'fixed'+r['k']]for i in np.where(layers==G.index((r['entropy'],r['context'])))[0])
   near(r['decode_tps'],z[0]/z[1]);near(r['e2e_tps'],z[2]/z[3])
   if z[4]:
    near(r['mean_k'],z[5]/z[4]);near(r['mean_L'],z[6]/z[4]);near(r['N_per_round'],z[0]/z[4]);near(r['ms_per_round'],1000*z[1]/z[4]);near(r['reads_per_1k'],1000*z[7]/z[0])
    for k in range(1,16):near(r[f'k{k}'],z[7+k])
  cellmap={}
  for r in cur['comparisons']:
   chosen=mask(r['scope']);name=r['reference'];metric=int(r['metric']=='e2e');j=1+metric*2
   gains=[];delivery=[];cost=[]
   for card in range(2):
    for length in (0,1):
     I=np.where(chosen & (device==card) & (layers%2==length))[0]
     if not len(I):continue
     cell=name,j,tuple(I)
     if cell not in cellmap:
      slow=(W[:,I]*totals[name][:,I,metric]).sum(1)if name in totals else W[:,I]@one[name][I,j]
      fast=W[:,I]@one['M1'][I,j]
      cellmap[cell]=np.log(slow/fast)
     gains.append(cellmap[cell])
     if metric==0 and name!='A1':
      ref=one[name][I].sum(0);cand=one['M1'][I].sum(0)
      delivery.append(ref[4]/cand[4]);cost.append(cand[1]/cand[4]/(ref[1]/ref[4]))
   if delivery:
    near(r['delivery_ratio'],math.prod(delivery)**(1/len(delivery)))
    near(r['round_ms_ratio'],math.prod(cost)**(1/len(cost)))
   values=np.expm1(np.average(gains,axis=0))*100
   near(r['gain_pct'],values[0])
   ordered=sorted(values[1:])
   for level,f in ((.025,'lo95'),(.975,'hi95')):
    u=9999*level;pos=int(u);a=u-pos;near(r[f],ordered[pos]*(1-a)+ordered[pos+1]*a)
   sign=np.sign(one[name][chosen,j]-one['M1'][chosen,j])
   assert [int(r[x])for x in ('wins','ties','losses')]==[np.sum(sign==s)for s in (1,0,-1)]
   checked+=1
 return dict(contrasts=checked,intervals=checked,selection_rows=len(summary['selection']),rates=len(summary['rates']),pairs=len(summary['paired']),bootstrap=len(W)-1)
for model in sys.argv[1:]or ['4B','9B']:
 a,result=rebuild(model)
 result['checked']=examine(model,a)
 if model=='4B':result['scheduler_check']=examine(model,a,True)
 result['passed']=True
 (base/'tables'/model/'independent.json').write_text(json.dumps(result,indent=2))
 print(model,result)
