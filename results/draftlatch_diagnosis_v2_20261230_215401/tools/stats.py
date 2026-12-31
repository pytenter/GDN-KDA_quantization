"""Public recomputation. Python >=3.9, no CUDA. Reject incomplete panels unless --partial."""
import sys,csv,gzip,json,math,collections,statistics,hashlib,random
from pathlib import Path as P
from statistics import mean,median,geometric_mean as gm
data,out=map(P,sys.argv[1:3]);out.mkdir(exist_ok=True,parents=True)
partial='--partial'in sys.argv
def read(n):return list(csv.DictReader((data/(n+'.csv')).open()))
def write(n,rs):
 assert rs,n
 with (out/(n+'.csv')).open('w',newline='')as f:
  w=csv.DictWriter(f,list(rs[0]));w.writeheader();w.writerows(rs)
def group(q,func):
 d=collections.defaultdict(list)
 for x in q:d[func(x)].append(x)
 return d
def agg(items,k):return sum(float(z[k])for z in items)
def metric(q,k):return mean(float(z[k])for z in q)
def geo(xs):return math.exp(sum(math.log(x)*w for x,w in zip(xs,[.25,.25,.25,.125,.125])))
tasks=['MT','GSM','HE','8K','32K'];models=['9B','4B'];pri=['AR','A','SVIP','Step'];abcd=['A','B','C','D']
x=read('requests')
assert len(x)==len({(r['model'],r['id'],r['arm'],r['rep'])for r in x})
assert (len(x)==504 and json.load((data/'attestation.json').open())['complete'])or partial
if not partial:
 assert all(sum(r['model']==m and r['arm']==a for r in x)==(48 if a in pri else 20)for a in pri+abcd[1:]for m in models)
 for key,g in group(x,lambda z:(z['model'],z['id'])).items():
  assert len({(v['out_n'],v['stop'],v['prompt_n'])for v in g})==1 and all(v['ar_equal']=='1' for v in g)
  assert len(g)==(28 if g[0]['rep4way']=='1'else 16)
def key(z):return z['model'],int(z['id']),z['arm'],int(z['rep'])
ix={key(z):z for z in x}; rounds=collections.defaultdict(list); end={};sums=collections.Counter()
with gzip.open(data/'packets.csv.gz','rt')as f:
 for t in csv.DictReader(f):
  k=key(t);v=ix[k]
  n=int(t['n']);off=float(t['offset_s'])
  assert n>end.get(k,(0,0))[0] and off>=end.get(k,(0,0))[1]
  if k not in end:assert n==1 and abs(float(v['ttft_s'])-off)<1e-7
  end[k]=n,off
  sums[k]+=1
for k,v in ix.items():
 assert end[k][0]==int(v['out_n'])==int(v['decode_n'])+1
 assert abs(float(v['total_s'])-float(v['ttft_s'])-float(v['decode_s']))<1e-6 and end[k][1]<=float(v['total_s'])+1e-7
with gzip.open(data/'rounds.csv.gz','rt')as f:
 for r in csv.DictReader(f):
  k=key(r);q=rounds[k];assert int(r['index'])==len(q)
  assert int(r['before'])==(int(q[-1]['after'])if q else 1)
  assert int(r['graph_steps'])+1==int(r['k'])==int(r['width'])-1
  q.append(r)
for k,z in ix.items():
 if k[2]=='AR':continue
 rs=rounds[k];assert len(rs)==int(z['rounds'])
 assert agg(rs,'k')==int(z['proposed']) and agg(rs,'accepted')==int(z['accepted']) and agg(rs,'decisions')==int(z['calls'])
 parent=rounds[k[0],k[1],'A' if k[2]in abcd else k[2],0]
 assert len(rs)==len(parent)
 assert all(all(u[l]==v[l] for l in ('k','decisions','before','after','accepted','width'))for u,v in zip(rs,parent))
 assert int(rs[-1]['after'])==int(z['out_n'])
queue=[z for z in x if z['rep']!='0']
def summary(z):
 s=lambda a:agg(z,a)
 n=s('decode_n');d=s('decode_s');r=s('rounds')
 basic=dict(inputs=len({int(x['id'])for x in z}),timings=len(z),decode_n=int(n),sec=d,tps=n/d,ms_1k=d*1e6/n,ttft_ms=s('ttft_s')*1000/len(z),rounds=int(r))
 return dict(**basic,k=s('proposed')/r if r else '',L=s('accepted')/r if r else '',N=n/r if r else '',ms=d*1000/r if r else '',verifies_1k=s('verifies')*1000/n,decisions_1k=s('calls')*1000/n,mtp_steps_1k=(s('proposed')-r)*1000/n)
tab=[];macro=[];pairs=[];depth=[];avg4=[];pairtask=[]
for m in models:
 q=[z for z in queue if z['model']==m]
 for kind,arms in [('base',pri),('experiment',abcd)]:
  v=[z for z in q if z['arm']in arms and (kind=='base' or z['rep4way']=='1')]
  for rep in ('1','2','3','pool'):
   sel=[j for j in v if rep=='pool'or j['rep']==rep]
   vals={};ts=tasks if not partial else [d for d in tasks if any(z['task']==d for z in sel)]
   for a in arms:
    for d in ts:
     e=[z for z in sel if z['arm']==a and z['task']==d]
     if not e:continue
     v0=summary(e);vals[a,d]=v0;tab.append(dict(model=m,panel=kind,rep=rep,arm=a,task=d,**v0))
    if len(ts)==5 and all((a,d) in vals for d in ts):
     tps=geo([vals[a,d]['tps'] for d in ts]);base=geo([vals['A' if kind=='experiment'else 'AR',d]['tps'] for d in ts])
     macro.append(dict(model=m,panel=kind,rep=rep,arm=a,tps_geo=tps,ratio_to_base=tps/base,A_vs_arm_pct=100*(geo([vals['A',d]['tps'] for d in ts])/tps-1)if a not in ('AR','A') else ''))
   if kind=='experiment':
    for scope in ts+['pool']:
     e=[j for j in sel if j['task']==scope or scope=='pool']
     if not all(any(j['arm']==a for j in e)for a in abcd):continue
     refs={a:[j for j in e if j['arm']==a]for a in abcd}
     rds=[r for j in refs['A']for r in rounds[key(j)]]
     assert all(agg(h,'rounds')==len(rds) and agg(h,'decode_n')==agg(refs['A'],'decode_n')for h in refs.values())
     num=sum(int(j['k'])<15 for j in rds)
     for a,b in [('B','A'),('C','A'),('D','B'),('D','A'),('D','C')]:
      us=(agg(refs[a],'decode_s')-agg(refs[b],'decode_s'))*1e6
      pairs.append(dict(model=m,task=scope,rep=rep,diff=a+'-'+b,n=len(rds),added=num,delta_us=us,us_round=us/len(rds),us_event=us/num if num else '',delta_tps_pct=100*(agg(refs[b],'decode_s')/agg(refs[a],'decode_s')-1)))
    if len(ts)==5:
     for a,b in [('B','A'),('C','A'),('D','B'),('D','A'),('D','C')]:
      s=[j for j in pairs if j['model']==m and j['rep']==rep and j['diff']==a+'-'+b and j['task']!='pool']
      assert [j['task']for j in s]==tasks
      avg4.append(dict(model=m,rep=rep,diff=a+'-'+b,us_round=sum(j['us_round']*w for j,w in zip(s,[.25,.25,.25,.125,.125])),us_event=sum(j['us_event']*w for j,w in zip(s,[.25,.25,.25,.125,.125])),delta_tps_pct=100*(geo([1+j['delta_tps_pct']*.01 for j in s])-1)))
 for (a,k),rs in group([w for z in q if z['arm']!='AR'for w in rounds[key(z)]],lambda z:(z['arm'],int(z['k']))).items():
  n=agg(rs,'after')-agg(rs,'before');depth.append(dict(model=m,arm=a,k=k,rounds=len(rs),emitted=n,mean_N=n/len(rs),calls=agg(rs,'decisions'),wait_ms=metric(rs,'wait_ns')/1e6,switch_us=metric(rs,'switch_ns')/1000,wall_ms=metric(rs,'wall_ns')/1e6,cpu_forward_ms=metric(rs,'forward_ns')/1e6))
 for (i,rep),rs in group(q,lambda z:(int(z['id']),z['rep'])).items():
  rates={j['arm']:float(j['decode_n'])/float(j['decode_s']) for j in rs}
  if not all(a in rates for a in pri):continue
  pairtask.append(dict(model=m,id=i,rep=rep,task=rs[0]['task'],**{a:rates.get(a,'') for a in pri+abcd[1:]},A_vs_SVIP_pct=100*(rates['A']/rates['SVIP']-1),A_vs_Step_pct=100*(rates['A']/rates['Step']-1)))
write('actual',tab);write('pair_cost',pairs);write('by_depth',depth);write('by_input',pairtask)
if macro:write('new_macro',macro)
if avg4:write('weighted_cost',avg4)
print('verified',len(ix),'observations',len(queue),'unprobed',sum(len(r)for r in rounds.values()),'matched SD emitting rounds')
