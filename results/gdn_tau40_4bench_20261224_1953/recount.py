"""Offline independent verification. No private files, GPU, model or historical outputs required."""
import csv,gzip,hashlib,json,sys,math,os,collections
from pathlib import Path
for key in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):os.environ[key]='1'
import numpy as np
if not __debug__:raise RuntimeError("Do not disable assertions")
root=Path(__file__).resolve().parent
def rd(p):return json.loads(p.read_bytes())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(p):
 with p.open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def output(p,x):
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(x[0]));w.writeheader();w.writerows(x)
def valid(id):return len(id)==64 and set(id)<=set('0123456789abcdef')
def check_scope(sc):
 d=root/sc
 a=rd(d/'audit_raw.json');q=rd(d/'queue.json'); c=rd(d/'recheck.json')
 assert rd(d/'COMPLETED.json')['audit']==digest(d/'audit_raw.json')
 assert all(a[field] is True for field in ('a1_ok','identity_ok','timing_ok','policy_ok','coverage_ok','graph_ok'))
 assert q['physical']==a['physical']==c['requests']=={'short':3840,'speed':320}[sc] and c['passed']
 assert digest(d/'jobs.csv')==q['jobs'] and digest(d/'selection.csv')==q['selection']
 plan=[j for j in rows(root/'jobs.csv') if j['scope']==sc];assert plan==rows(d/'jobs.csv')
 data=[]
 for card in ('0','1'):
  name=f'gpu{card}.csv';assert digest(d/name)==a['sha256'][name]
  part=rows(d/name);assert all(x['gpu']==card for x in part) and len(part)*2==len(plan)
  data+=part
 bycode={};indexed={}
 for x,j in zip(data,plan,strict=True):
  assert all(x[k]==v for k,v in j.items())
  u=x['job_id'];assert u not in bycode and x['run_id']==a['run_id']==q['run_id'] and x['protocol']==a['protocol']
  bycode[u]=x;m=x['model'];h=x['unit'];arm=x['arm'];t=x['turn']
  assert x['fresh']==x['ids_equal']=='1' and q['arms'][arm]==x['method']
  assert all(valid(x[z])for z in ('raw_sha','input_sha256','output_sha256'))
  assert (m,h,t,arm) not in indexed
  indexed[m,h,t,arm]=x
  ar=indexed[m,h,t,'AR']
  assert all(x[k]==ar[k] for k in ('input_sha256','input_tokens','output_sha256','output_tokens','history_sha256','stop','gpu'))
  assert x['history_sha256']==(indexed[m,h,'1','AR']['output_sha256'] if t=='2' else '')
  limit=1024 if sc=='short' else 4096
  assert 1<=int(x['output_tokens'])<=limit==int(x['max_new_tokens'])
  assert x['stop']=='stop' or (x['stop']=='length' and int(x['output_tokens'])==limit)
  assert x['first_tokens']=='1' and int(x['decode_tokens'])==int(x['output_tokens'])-1
  assert float(x['seconds'])>0 and float(x['decode_seconds'])>=0
 stream={};packets=rounds=0
 f=d/'public/packets.csv.gz';assert digest(f)==c['streams_sha']
 with gzip.open(f,'rt') as fi:
  for z in csv.DictReader(fi):
   i=z['job_id'];p=int(z['packet']);n=int(z['n']);off=float(z['offset']);packets+=1
   if i not in stream:
    assert p==n==1 and off>0
    stream[i]=[0,0,0,off]
   prev,num,last,first=stream[i]
   assert p==prev+1 and n>num and off>=last
   stream[i]=[p,n,off,first]
 assert set(stream)==set(bycode)
 totals=collections.defaultdict(collections.Counter)
 f=d/'public/rounds.csv.gz';assert digest(f)==c['rounds_sha']
 with gzip.open(f,'rt') as fi:
  for z in csv.DictReader(fi):
   i=z['job_id'];x=bycode[i];a0=x['arm'];v=totals[i];rounds+=1
   k,L,b,e,j,extra=map(int,(z['k'],z['accepted'],z['before'],z['after'],z['round'],z['one_more']))
   assert a0!='AR' and j==v['rounds']+1 and b==v['decode_tokens']+1
   assert 1<=k<=15 and 0<=L<=k and 1<=e-b<=L+1 and (e-b==L+1 or e==int(x['output_tokens']))
   assert z['graph']=='1' and int(z['width'])==k+1 and int(z['draft_steps'])==k-1
   ms=[int(w) for w in z['decisions'].split()]; aseq=list(map(int,z['actions'].split()))
   m=len(ms);assert 1<=m<=14 and ms==list(range(1,m+1)) and aseq==[-1]*(m-1)+[k]
   assert k in (m,m+1) and extra in (0,1) and (not extra or a0=='FULL40')
   if a0=='STATIC40':assert k==5 and m==4
   if a0=='FULL40':assert k==m+1
   if a0=='NOLOCK40':assert k==m or (k==15 and m==14)
   assert int(z['wall_ns'])>0 and int(z['wait_ns'])>=0
   for key,val in zip(('rounds','accepted','proposed','decode_tokens','decisions','one_more','wall_ns','sync_ns','switch_ns','feedback_reads',k),(1,L,k,e-b,m,extra,int(z['wall_ns']),int(z['wait_ns']),int(z['switch_ns']),int(z['feedback_read']),1)):v[key]+=val
 assert rounds==c['rounds']==a['counts']['rounds'] and packets==c['packets']==a['counts']['packets']
 for i,x in bycode.items():
  _,n,last,tt=stream[i]
  assert n==int(x['output_tokens']) and last<=float(x['seconds']) and tt==float(x['ttft'])
  dt=float(x['seconds'])-tt;assert abs(dt-float(x['decode_seconds']))<1.e-8
  x['decode_seconds']=repr(dt)
  if x['arm']=='AR':
   assert i not in totals and x['rounds']==''
  else:
   v=totals[i]
   assert all(v[k]==int(x[k]) for k in ('rounds','proposed','accepted','decode_tokens','decisions','one_more','wall_ns','sync_ns','switch_ns','feedback_reads'))
   assert int(x['verify_count'])==v['rounds']+int(x['non_emitting'])
   assert list(map(int,x['depth_hist'].split()))==[v[k]for k in range(1,16)]
 print(sc,'pass',dict(requests=len(data),packets=packets,rounds=rounds))
 return data
tasks=['MT','GSM','HE','8K','32K']
arms=['AR','FULL40','STATIC40','NOLOCK40','NOEXT40']
pairs=[(1,2,'prediction'),(1,3,'stopping'),(4,3,'lock_given_no_extension'),(1,4,'extension_given_lock')]
def recalc(allrows,B=50000):
 samples=rows(root/'panel.csv'); subject={r['unit']:r for r in samples};assert len(subject)==352
 idx=collections.defaultdict(list)
 for r in allrows:
  u=r['unit'];v=subject[u]
  assert all(v[j]==r[j] for j in ('unit','dataset','gpu','stratum','fold'))
  if r['scope']=='speed':assert v['fingerprint']==r['input_sha256'] and v['length']==r['input_tokens']
  idx[r['model'],r['dataset'],u,r['arm']].append(r)
 assert len(allrows)==len(set(r['raw_sha'] for r in allrows))==4160 and len(idx)==3520
 assert sum(r['arm']=='AR' for r in allrows)==832
 tbl=root/'tables';checked=collections.Counter();residual=collections.defaultdict(float)
 def catalog(title,cols,n):
  sheet=rows(tbl/(title+'.csv'));pool={tuple(r[z] for z in cols):r for r in sheet}
  assert len(sheet)==len(pool)==n
  def comp(key,**params):
   ref=pool.pop(tuple(map(str,key)));assert set(ref)==(set(cols)|set(params)),set(ref)^set(cols)^set(params)
   for k,a in params.items():
    b=ref[k]
    if isinstance(a,str):assert a==b,(key,k,a,b)
    else:
     diff=abs(float(a)-float(b))
     assert diff<1.e-7,(key,k,a,b)
     residual[title]=max(diff,residual[title])
   checked[title]+=1
  return comp
 cr=catalog('rates',['model','dataset','arm'],50)
 ce=catalog('effects',['model','dataset','effect','metric'],80)
 ca=catalog('aggregate',['model','scope','effect','metric'],48)
 cd=catalog('depth',['model','dataset','arm','k'],600)
 rng=np.random.Generator(np.random.PCG64(446))
 logs=collections.defaultdict(list);check=[]
 for ds in tasks:
  # One random weight matrix per stratum, shared by both models and all arms.
  mat=[]
  for card in ('0','1'):
   strata=collections.defaultdict(list)
   for x in samples:
    if (x['gpu'],x['dataset'])==(card,ds):strata[x['stratum']].append(x['unit'])
   units=[];codes=[]
   for st,uu in sorted(strata.items()):
    n=len(uu);units.extend(sorted(uu));codes.append(rng.multinomial(n,np.full(n,1/n),size=B))
   mat.append((units,np.concatenate(codes,axis=1).astype('float64')))
  for model in ('9B','4B'):
   cards=[];pool=collections.defaultdict(list)
   for units,w in mat:
    # matrix columns: method x [decode time, full time, delivered after first, total output]
    vals=np.zeros((len(units),5,4))
    for i,u in enumerate(units):
     for j,arm in enumerate(arms):
      group=idx[model,ds,u,arm];assert len(group)==(2 if ds=='MT' else 1)
      for z in group:
       vals[i,j]+=list(map(float,[z[k] for k in ['decode_seconds','seconds','decode_tokens','output_tokens']]))
      pool[arm]+=group
    assert np.all(vals[:,:,2:]==vals[:,0:1,2:])
    sum0=vals.sum(axis=0)
    simulated=(w@vals[:,:,:2].copy().reshape(len(units),10)).reshape(B,5,2)
    cards.append((sum0,simulated,vals))
   raw=np.stack([x[0] for x in cards]);pooled=raw.sum(axis=0);tps=raw[:,:,2:]/raw[:,:,:2]
   geomean=np.sqrt((tps/tps[:,0:1,:]).prod(axis=0))
   for j,arm in enumerate(arms):
    q=pool[arm]
    def count(col):return sum(int(z[col]) for z in q)
    params=dict(requests=len(q),subjects=len(q)//(2 if ds=='MT' else 1),ttft_ms=1000*sum(float(z['ttft']) for z in q)/len(q))
    for h,metric in enumerate(('decode','e2e')):
     for b in [0,1]:params[metric+'_gpu'+str(b)]=tps[b,j,h]
     params[metric+'_tps']=pooled[j,2+h]/pooled[j,h]
     params[metric+'_xAR']=geomean[j,h]
    params.update(dict.fromkeys('rounds mean_k mean_L delivered_per_round round_ms decisions_per_round decisions_per_1k_tokens terminal_step_pct extension_pct over8_pct'.split(),''))
    if j:
     n=count('rounds');k=count('proposed');q1=count('decisions');num=count('decode_tokens')
     hist=np.array([list(map(int,z['depth_hist'].split()))for z in q]).sum(axis=0)
     assert hist.sum()==n
     params.update(rounds=n,mean_k=k/n,mean_L=count('accepted')/n,delivered_per_round=num/n,round_ms=1000*pooled[j,0]/n,decisions_per_round=q1/n,decisions_per_1k_tokens=q1*1000/num,terminal_step_pct=100*(k-q1)/n,extension_pct=count('one_more')*100/n,over8_pct=hist[8:].sum()*100/n)
     for k0,y in enumerate(hist,1):cd((model,ds,arm,k0),rounds=y,pct=y*100/n)
    cr((model,ds,arm),**params)
   for i,j,desc in pairs:
    for h,metric in enumerate(['decode','e2e']):
     card_ratios=tps[:,i,h]/tps[:,j,h]
     est=float(np.sqrt(card_ratios.prod())); sims=[a[:,j,h]/a[:,i,h] for _,a,_ in cards]
     vals=np.r_[est,np.sqrt(sims[0]*sims[1])]
     logs[model,desc,metric].append(vals)
     pct=100*(vals-1);lo,hi,lb,ub=np.percentile(pct[1:],[2.5,97.5,0.125,99.875])
     if h!=0 or i!=1 or j==4:lb=ub=''
     diff=np.concatenate([t[:,j,h]-t[:,i,h] for _,_,t in cards])
     ce((model,ds,desc,metric),numerator=arms[i],denominator=arms[j],gain_pct=pct[0],lo95=lo,hi95=hi,lo_family=lb,hi_family=ub,gpu0_pct=100*(card_ratios[0]-1),gpu1_pct=100*(card_ratios[1]-1),wins=(diff>0).sum(),ties=(diff==0).sum(),losses=(diff<0).sum())
 for (m,d,h),vals in logs.items():
  i,j=next((i,j)for i,j,desc in pairs if desc==d)
  short=(vals[0]*vals[1]*vals[2])**(1/3);long=np.sqrt(vals[3]*vals[4])
  for name,a in [('short3',short),('speed_dev',long),('four_descriptive',(short**3*long)**.25)]:
   pct=(a-1)*100;lo,hi=np.percentile(pct[1:],[2.5,97.5])
   ca((m,name,d,h),numerator=arms[i],denominator=arms[j],gain_pct=pct[0],lo95=lo,hi95=hi)
 assert checked==dict(rates=50,depth=600,effects=80,aggregate=48)
 return dict(checked=dict(checked),max_abs_difference=dict(residual),bootstrap=B,batch=rd(root/'short/queue.json')['run_id'].removesuffix('_short'),sha256={p.name:digest(p) for p in tbl.glob('*.csv')})
if __name__=='__main__':
 data=check_scope('short')
 if '--short-only' not in sys.argv:
  data.extend(check_scope('speed'))
  assert rd(root/'DONE.json')['report']==digest(root/'tables/REPORT.md')
  print(json.dumps(recalc(data),sort_keys=True,indent=2))
