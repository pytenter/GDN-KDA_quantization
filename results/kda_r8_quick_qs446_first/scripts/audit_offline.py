"""Independent audit of the 43 offline policies. Use in the private environment only."""
from pathlib import Path
import hashlib, json, csv, os, random, statistics, math
from collections import Counter,defaultdict
import numpy as np
assert __debug__
base=Path(os.environ['BASE']); nx=Path(os.environ['NX']); tool=Path(os.environ['QC'])
old=nx.parent/'kda_r8_p41_p42_20261221_0949'
dest=base/'sanitized';dest.mkdir(exist_ok=True)
def read(f):return json.loads(f.read_bytes())
def rows(p):
 with p.open() as f:return list(csv.DictReader(f))
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def save(file,items):
 with (dest/file).open('w') as f:
  w=csv.DictWriter(f,list(items[0]));w.writeheader();w.writerows(items)
models=read(nx/'bundle/models.json'); src=read(old/'frozen/models.json')['C3']
ctrl=read(base/'control.json');plans=read(tool/'variants.json')
assert plans==ctrl['arms'] and len(plans)==44 and ctrl['unweighted_max_error']<1e-5
assert sha(nx/'bundle/models.json')==read(nx/'bundle/ready.json')['sha']
pan=read(old/'frozen/panel.json')
hist={(x['key'],int(x['anchor'])):x for x in pan}
assert len(hist)==246 and Counter(x['band'] for x in pan)=={'8K':127,'32K':119}
timer={}
for f in (nx/'price'/'receipts').glob('*.json'):
 proof=read(f);assert proof['protocol']==sha(nx/'protocol.json')
 for path,h in proof['files'].items():
  if not path.endswith('.cost'):continue
  assert sha(nx/path)==h
  x=read(nx/path); pair=(x['key'],int(x['anchor']));matrix={}
  for r in x['wall']:
   i=int(r['step'])
   assert int(r['k'])==i and int(r['width'])==i+1 and int(r['n'])==min(i,hist[pair]['L'])+1
   assert (i,r['rep']) not in matrix
   matrix[i,r['rep']]=r['wall_ns']
  assert len(matrix)==45
  t=[statistics.median(v for (k,r),v in matrix.items() if i==k) for i in range(1,16)]
  assert pair not in timer
  timer[pair]=t
assert timer.keys()==hist.keys()
actions={(r['method'],r['key'],int(r['anchor'])):(int(r['k']),int(r['reads'])) for r in rows(base/'offline_actions.csv')}
assert len(actions)==43*246
compare={(r['variant'],r['key'],int(r['anchor'])):int(r['k']) for r in rows(Path(os.environ['SINGLE_PATHS']))}
assert len(compare)==738
checked=0;off=[];rates=defaultdict(list)
def choose(policy,r):
 arm=plans[policy];kind=arm['kind']
 if policy=='Segmented3':return 3,0
 f=str(r['fold']);b=r['band'];model=models[f];price=model['prices'][b]
 assert r['key'] in model['test'] and r['key'] not in model['train']
 charge=np.asarray(price['charge'],np.float32)
 assert np.allclose(np.array(price['seconds'])*price['rho'],charge,atol=1.e-6,rtol=1.e-6)
 count=0;m=arm['m'] or 1
 while True:
  count+=1
  hp=src[f]['heads'][str(m)] if arm['weight']==1 else ctrl['trained'][policy][f]
  mean,sd,w,bias=[np.array(hp[n],'f') for n in ['mean','std','w','b']]
  inp=np.array(r['prob'][:m],'f')
  logits=np.clip((inp-mean)/sd,-12,12)@w+bias
  p=np.minimum.accumulate(1/(1+np.exp(-np.clip(logits,-40,40))))
  slope,intercept=np.array(model['cal'][b][m-1],'f')
  prob=np.clip(p,1.e-5,1.-1.e-5)
  q=np.minimum.accumulate(np.where((slope==1)&(intercept==0),p,1/(1+np.exp(-np.clip(slope*np.log(prob/(1-prob))+intercept,-45,45)))))
  val=(1+q.cumsum()-np.float32(arm['alpha'])*charge)[m-1:]
  pick=m+int(np.argmax(val))
  if kind=='probe':return 3,count
  if kind=='S':return pick,count
  if kind=='Strict':
   if pick==m or m==14:return pick,count
   m+=1;continue
  assert policy in ('D','D0')
  v=q.clip(1.e-6,1-1.e-6)
  ent=-np.mean(v*np.log(v)+(1-v)*np.log(1-v))
  rank=np.sort(val)
  feat=np.hstack([q,q**2,rank[-1:],np.array([ent,rank[-1]-rank[-2]],'f'),q[m-1:m+1]*(1-q[m-1:m+1])])
  mu,std,coef,off0=[np.array(t,'f') for t in model['d2'][policy][m-1]]
  diff=np.clip((feat-mu)/std,-12,12)@coef+off0
  options=[(float(diff[z-1]),-z) for z in (1,2) if m+z<15]
  delta,neg=max(options,default=(0,0))
  if delta<=0:return pick,count
  m-=neg
for name in plans:
 if name=='Native3':continue
 cache={}
 for (key,anchor),r in sorted(hist.items()):
  f=str(r['fold']);b=r['band'];spec=plans[name]
  if name.startswith('Feed'):
   if key not in cache:
    pr=np.array(ctrl['prior'][f][b])
    assert np.allclose(pr,np.mean([np.arange(1,16)<=x['L'] for x in pan if str(x['fold'])!=f and x['band']==b],axis=0))
    gen=random.Random(int(hashlib.sha256(f'446:{key}:r1'.encode()).hexdigest()[:16],16))
    cache[key]=pr*8,np.full(15,8.),gen
   pos,den,gen=cache[key];price=models[f]['prices'][b]['charge']
   greedy=np.argmax(np.minimum.accumulate(pos/den).cumsum()+1-price)+1
   k=15 if gen.random()<spec['epsilon'] else greedy
   inc=np.where(np.arange(1,16)<=greedy,1,20)
   den[:k]+=inc[:k];pos[:min(k,r['L'])]+=inc[:min(k,r['L'])]
   cnt=0
  else:k,cnt=choose(name,r)
  assert (k,cnt)==actions[name,key,anchor],(name,key,anchor)
  if name in ('S1a100','S2a100','S3a100'):
   assert compare[name[:2],key,anchor]==k;checked+=1
  rates[name,b].append([k,cnt,min(k,r['L'])+1,timer[key,anchor][k-1],int(k>=4),int(k>=4 and r['L']>=4)])
assert checked==738
for r in rows(base/'offline_gross.csv'):
 name,b=r['method'],r['band']
 a=np.array(rates[name,b]);fixed=np.array(rates['Segmented3',b])
 k,cnt,n,ns,long,hits=a.sum(0);_,_,n3,t3,_,_=fixed.sum(0)
 assert len(a)==int(r['n']) and (cnt,long,hits)==tuple(int(r[t]) for t in ('reads','depth4plus','accepted4'))
 benefit=100*((n/ns)/(n3/t3)-1); budget=(n/n3*t3-ns)/len(a)/1000
 assert abs(benefit-float(r['gross_vs_segmented3_pct']))<1.e-8 and abs(budget-float(r['us_available_per_round']))<1.e-7
 t4=[timer[ix][3]-timer[ix][2] for ix in timer if hist[ix]['band']==b]
 off.append(dict(**r,mean_depth=k/len(a),delivered=int(n),delivered_ref=int(n3),median_extra_3_to_4_us=statistics.median(t4)/1000,mean_extra_3_to_4_us=statistics.mean(t4)/1000))
assert len(off)==86
save('offline_checked.csv',off)
print('OK',len(actions),checked,ctrl['unweighted_max_error'],len(off))
