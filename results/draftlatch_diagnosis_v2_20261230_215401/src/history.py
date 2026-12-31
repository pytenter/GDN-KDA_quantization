import csv,gzip,collections,statistics,math,itertools,sys,hashlib
from pathlib import Path
root=Path(sys.argv[1])/'results';out=Path(sys.argv[2]);out.mkdir(exist_ok=True)
def get(name):return next(root.glob(name+'*'))
old=get('gdn_formal_4090_20261225')/'GDN_Formal_4090_Results';pc=get('gdn_p0c_hibana_')/'P0_local_results';new=get('draftlatch_single104_20261229');ab=get('gdn_tau40_4bench_');rl=get('gdn_tau40_pred_cost_')/'TAU40_P1_Results'
def load(f):
 with f.open(newline='')as stream:return list(csv.DictReader(stream))
def write(n,rows):
 with (out/(n+'.csv')).open('w',newline='')as f:
  w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def G(rows,fn):
 d=collections.defaultdict(list)
 for r in rows:d[fn(r)].append(r)
 return d
def arm(r):
 a=r.get('method',r.get('arm'))
 if a.startswith('fixed'):return 'Fixed'
 return {'ar':'AR','linearTau11':'DL','single104':'DL','svip-tuned':'SVIP','static5':'Static','linearStatic11':'Static','linno':'Step','stepwise':'Step'}.get(a)
def key(r):return r['model'],r['dataset'],r['unit'],r['turn']
def gm(a):return statistics.geometric_mean(a)
def avg(q):return math.exp(sum(math.log(x)*w for x,w in zip(q,[.25,.25,.25,.125,.125])))
def pct(x):return 100*(x-1)
def stats(q):
 s=lambda k:sum(float(x[k] or 0)for x in q)
 n=s('decode_tokens'); t=s('decode_seconds'); l=s('rounds'); div=l or 1
 assert n>0 and 0<t and all(int(x['decode_tokens'])+1==int(x['output_tokens']) and abs(float(x['seconds'])-float(x['ttft'])-float(x['decode_seconds']))<1e-4 for x in q)
 return dict(requests=len(q),in_avg=s('input_tokens')/len(q),out_avg=s('output_tokens')/len(q),decode_n=n,seconds=t,tps=n/t,ms_per_1k=t*1e6/n,rounds=l,k=s('proposed')/div if l else '',N=n/div if l else '',ms=t*1000/div if l else '',verify_1k=sum(int(x.get('verifies',x.get('verify_count','')) or 0) if 'extra_rounds' not in x else int(x['rounds'] or 0)+int(x['extra_rounds'] or 0) for x in q)*1000/n if l else '',reads_1k=s('calls')*1000/n if l else '',accept=s('accepted')/div if l else '')
N=load(new/'requests.csv'); batches={'SH':load(old/'requests.csv'),'PC':[r for r in load(pc/'requests.csv') if r['stage']in ('short','long')],'DL':[r for r in N if 'main' in r['role'].split('+')],'SHabl':sum([load(f)for f in ab.glob('*/gpu?.csv')],[]),'DLabl':[r for r in N if 'abl' in r['role'].split('+')]}
ix={}; raws={}
for b,rr in batches.items():
 for x in rr:
  a=arm(x)
  if a is None:continue
  k=key(x);assert (b,k,a)not in ix
  ix[b,k,a]=x;raws[b,x['job_id']]=(k,a);x['calls']=x.get('calls',x.get('decisions',0))
keys=[k for b,k,a in ix if b=='SH' and a=='AR'];assert len(keys)==896
for k in keys:
 for b in ['SH','PC','DL']:
  for a in ['AR','Fixed','DL','SVIP']:assert (b,k,a)in ix
for b in ['SH','PC','DL']:
 for k in keys:
  x=ix[b,k,'AR']
  assert all(all(x[c]==ix[b,k,a][c] for c in ('input_tokens','output_tokens','stop')) for a in ['DL','SVIP','Fixed'])
# Match the complete ordered tuple in each emitting verification round, not just k.
tr={};bins=collections.defaultdict(lambda:[0,0,0,0]); rc=collections.Counter()
for b,dirs,files in [('SH',old,['short_rounds','speed_rounds']),('PC',pc,['rounds'])]:
 for f in files:
  with gzip.open(dirs/(f+'.csv.gz'),'rt')as s:
   cr=csv.reader(s);hdr=next(cr);wall=hdr.index('wall_ns');sw=hdr.index('switch_ns');wt=hdr.index('sync_ns' if b=='PC' else 'wait_ns')
   for r in cr:
    if (b,r[0])not in raws:continue
    k,a=raws[b,r[0]];z=ix[b,k,a]; m=k[0]
    if a not in ('DL','SVIP','Fixed'):continue
    pos=(k,a,r[2]);path=tuple(r[2:7]);act=tuple(r[7:9])
    depth=int(r[4]);assert int(r[6])==depth+1
    nh=len(r[7].split())
    if b=='SH':
     assert pos not in tr;tr[pos]=(path,act)
    else:
     assert tr.pop(pos)==(path,act)
     z['calls']+=nh
    for band in ['all','1' if depth==1 else ('15' if depth==15 else '2-14')]:
     v=bins[m,b,a,band]
     for i,vv in enumerate([int(r[wall]),int(r[wt]),int(r[sw]),nh]):v[i]+=vv
     rc[m,b,a,band]+=1
assert not tr
write('trajectory',[dict(model=m,batch=b,arm=a,k=d,full_n=rc[m,b,a,d],matched_n=rc[m,b,a,d],wall_ms=v[0]/rc[m,b,a,d]/1e6,host_wait_ms=v[1]/rc[m,b,a,d]/1e6,switch_ms=v[2]/rc[m,b,a,d]/1e6,reads=v[3]/rc[m,b,a,d]) for (m,b,a,d),v in sorted(bins.items())])
datasets=['MT','GSM','HE','8K','32K'];models=['9B','4B']; grid=[];agg={};per={}; roles={}
for (m,b,a,d),vals in sorted(G(list(ix),lambda x:(x[1][0],x[0],x[2],x[1][1])).items()):
 q=[ix[v] for v in vals]; grid.append(dict(model=m,batch=b,method=a,task=d,**stats(q)))
 shards=G(q,lambda x:ix['SH',key(x),'AR']['gpu'] if b=='PC' else x['gpu'])
 assert len(shards)==2
 p=[stats(v)for v in shards.values()]
 per[m,b,a,d]={k:gm([x[k]for x in p]) for k in ('tps','ms','N','k','reads_1k') if p[0][k]!='' and all(x[k]>0 for x in p)}
write('workloads',grid)
for m,b,a,d in per:
 agg[m,b,a]={k:avg([per[m,b,a,j][k]for j in datasets])for k in per[m,b,a,d]}
write('macro',[dict(model=m,batch=b,method=a,**{c:v.get(c,'') for c in ['tps','N','ms','k','reads_1k']}) for (m,b,a),v in agg.items()])
changes=[]
paper={(x['model'],x['workload'],x['contrast']):x for x in load(out/'ablation_by_workload.csv')}
for m in models:
 for d in datasets:
  for arm0,c in [('Step','stopping'),('Static','prediction')]:
   z=pct(per[m,'SHabl','DL',d]['tps']/per[m,'SHabl',arm0,d]['tps']);assert abs(z-float(paper[m,d,c]['tokens_per_s_change_pct']))<.0001,(m,d,z)
 for a,ba,bb in [('Step','SHabl','DLabl'),('Static','SHabl','DLabl'),('SVIP','SH','PC'),('SVIP','PC','DL'),('SVIP','SH','DL'),('Fixed','SH','DL')]:
  def ratio(b,k):return agg[m,b,'DL'][k]/agg[m,b,a][k]
  d,e=[ratio(b,'N')for b in [ba,bb]]; x,y=[ratio(b,'ms')for b in [ba,bb]]
  u=50*(e-d)*(1/x+1/y);v=50*(d+e)*(1/y-1/x)
  assert abs(u+v-100*(e/y-d/x))<1e-8
  changes.append(dict(model=m,ref=a,start=ba,end=bb,old_gain=pct(d/x),new_gain=pct(e/y),delivery_old_pct=pct(d),delivery_new_pct=pct(e),time_old_pct=pct(x),time_new_pct=pct(y),N_contribution_pp=u,time_contribution_pp=v,budget_ms=agg[m,bb,'DL']['ms']*(1-(e/y)/(d/x))))
write('decomposition',changes)
ars=[]
for m in models:
 for aa,bb in [('SH','PC'),('PC','DL'),('SH','DL')]:
  def t(b,a):return agg[m,b,a]['tps']
  ar=t(bb,'AR')/t(aa,'AR');dl=t(bb,'DL')/t(aa,'DL')
  ars.append(dict(model=m,original=aa,comparison=bb,ar_pct=pct(ar),dl_pct=pct(dl),svip_pct=pct(t(bb,'SVIP')/t(aa,'SVIP')),old_x=t(aa,'DL')/t(aa,'AR'),new_x=t(bb,'DL')/t(bb,'AR'),log_dl=math.log(dl),log_ar_negative=-math.log(ar),log_delta=math.log(dl/ar)))
write('ar_log',ars)
paired=[]
for m in models:
 for v,f,w,h in [('SH',rl,'verify','delta_decode_us'),('DL',new,'verifies','delta')]:
  c=[x for x in load(f/'cost_pairs.csv')if x['model']==m];assert len(c)==128
  for d in ['all','8K','32K']:
   for k in ['all','3','5','8','12']:
    z=[x for x in c if (x['dataset']==d or d=='all') and (x['k']==k or k=='all')]
    paired.append(dict(model=m,batch=v,dataset=d,k=k,pairs=len(z),ms=sum(float(x[h])for x in z)/sum(int(x[w])for x in z)*(1000 if v=='DL' else .001)))
write('fixed_cost',paired)
print('verified',len(keys),len(grid),len(changes))
