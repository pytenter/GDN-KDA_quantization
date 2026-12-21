"""Pure CPU audit, from deidentified request and round receipts. Python >=3.10, stdlib."""
from collections import defaultdict,Counter
from statistics import fmean as avg,median,geometric_mean as gm
from pathlib import Path
import csv,math,hashlib,json,sys,gzip
root=Path(__file__).resolve().parent
out=root if len(sys.argv)<2 else Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True)
D=root/'data'
def js(n):return json.loads((D/(n+'.json')).read_bytes())
def lines(n):
 p=D/(n+'.jsonl')
 if n in ('screen_rounds','confirm_rounds'):
  with gzip.open(str(p)+'.gz','rt',encoding='utf-8') as src:return [json.loads(s)for s in src]
 return [json.loads(s)for s in p.read_text(encoding='utf-8').splitlines()]
def put(n,v):(out/n).write_text(json.dumps(v,sort_keys=True,allow_nan=False,indent=2,ensure_ascii=False)+'\n')
def clean(v):
 if isinstance(v,float):return f'{v:.3f}'
 return v
def save(n,rows):
 with (out/(n+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
  writer.writeheader()
  for row in rows:writer.writerow({k:clean(v) for k,v in row.items()})
def grouped(rows,*keys):
 g=defaultdict(list)
 for r in rows:g[tuple(r[k] for k in keys)].append(r)
 return g
def tot(rows,field):return sum(x[field] for x in rows)
def stats(rows):
 r=tot(rows,'decode_tokens');t=tot(rows,'decode_seconds')
 s=dict(n=len(rows),out=tot(rows,'output_tokens'),decode_n=r,decode_s=t,decode_tps=r/t,end_tps=tot(rows,'output_tokens')/tot(rows,'seconds'),ttft_ms=1000*avg(x['ttft'] for x in rows),peak_alloc_mib=max(x['torch_allocator'][0]for x in rows)/2**20,peak_reserved_mib=max(x['torch_allocator'][1]for x in rows)/2**20,eos=sum(x['finish']=='stop' for x in rows))
 if rows[0]['method']!='ar':
  n=tot(rows,'rounds')
  s.update(rounds=n,verified=tot(rows,'verify_count'),k=tot(rows,'proposed')/n,L=tot(rows,'accepted')/n,N=sum(x['output_tokens']-1 for x in rows)/n,wall_ms=1000*t/n)
 return s
def change(a,b):return 100*(a/b-1)
def alias(m):return {'ar':'A1','linear11':'M1','linearM211':'M2'}.get(m,'Fixed')
Q=js('questions')
G=['low_speed8','low_speed32','high_speed8','high_speed32'];B=['speed8','speed32'];S=range(1,16)
summary={};correct={};tables=[];hist=[]
def dist(k,phase,g,m):
 n=len(k);count=Counter(k)
 hist.append(dict(phase=phase,group=g,method=m,n=n,mean_k=avg(k),**{f'ge{j}_pct':100*sum(t>=j for t in k)/n for j in (4,6,8)},**{f'k{d}':count[d]for d in S}))
def natural(label,n):
 r=lines(label);y=lines(label+'_rounds');assert len(r)==n
 idx=grouped(r,'gpu','key','method');assert len(idx)==len(r)
 steps=grouped(y,'gpu','key','method');flag=0
 for (gpu,key,m),(a,) in idx.items():
  assert Q[key]['input_sha256']==a['input_sha256'] and a['input_tokens']==Q[key]['n']
  assert a['output_tokens']==a['first_tokens']+a['decode_tokens'] and 0<a['first_tokens']<=a['output_tokens']<=a['limit']
  assert math.isclose(a['seconds'],a['ttft']+a['decode_seconds'],abs_tol=1e-7)
  assert a['finish'] in ('length','stop') and (a['finish']=='stop' or a['output_tokens']==a['limit'])
  if m=='ar':continue
  ref,=idx[gpu,key,'ar']
  assert all(a[j]==ref[j]for j in ('output_tokens','output_sha256','finish','limit','input_sha256'))
  seq=steps[gpu,key,m];p=1
  assert len(seq)==a['rounds']==a['verify_count']-a['non_emitting_rounds']
  assert tot(seq,'accepted')==a['accepted'] and tot(seq,'k')==a['proposed']
  for j,z in enumerate(seq):
   k=z['k'];assert z['idx']==j and z['before']==p and z['graph'] and z['verify_width']==k+1 and k in S
   p=z['after'];assert 1<=p-z['before']<=z['accepted']+1<=k+1 and sum(z['bursts'])==k-1
   if m.startswith('fixed'):assert k==int(m[5:]) and z['draft_graph_steps']==k-1 and not z['decisions']
   else:assert z['actions'][-1]==k and z['decisions']==list(range(1,len(z['decisions'])+1))
   if label=='short':
    assert z['finite_argmax'];wp,b,f=z['ring_before'];pos=z['accepted']+1+(0 if f else wp)
    # Final emitted round may have been cropped at the cap.
    if p<a['output_tokens']:assert z['ring_after']==[pos,(wp+b)%32 if f else b,int(pos+2*(k+1)>32)]
  assert p==a['output_tokens'];flag+=1
 correct[label]=dict(requests=n,matched=flag,ar=n-flag,rounds=len(y),width_checks=len(y),eos=sum(a['finish']=='stop'for a in r),capped=sum(a['finish']=='length' for a in r))
 return r,y
short,sy=natural('short',12)
assert min(js('p0')['counts'][x] for x in ['wrap','flush','partial','first','full','checks'])>0
if not (D/'screen.jsonl').exists():print(correct);sys.exit()
screen,sy1=natural('screen',128)
fixed={};r1=[];primary={}
for g in G:
 rates={}
 for k in range(16):
  m=f'fixed{k}' if k else 'ar'
  pair=sorted([x for x in screen if x['groupid']==g and x['method']==m],key=lambda x:x['gpu'])
  assert len(pair)==2 and [x['gpu']for x in pair]==[0,1] and all(a['gpu']==Q[a['key']]['gpu']for a in pair)
  t=[stats([x])['decode_tps'] for x in pair];rates[k]=gm(t)
  r1.append(dict(group=g,method=m,gpu0_tps=t[0],gpu1_tps=t[1],geomean_tps=rates[k],**stats(pair)))
 winner=max(S,key=lambda k:(rates[k],-k));fixed[g]=winner
 primary[g]=[winner,rates[winner],rates[3],rates[0]]
assert fixed==js('champions')
summary['champions']=primary
save('T1_fixed_depth',r1)
save('T1_requests',[dict(key=a['key'],gpu=a['gpu'],method=a['method'],**stats([a]))for a in screen])
print('P1',primary)
if not (D/'fork.jsonl').exists():sys.exit()


def oracle(ns,ts,options):
 # Discrete fractional programming. At convergence, no other assignment
 # has positive total token excess over this rate.
 rate=0.
 for _ in range(100):
  choice=[max(options,key=lambda k:n[k]-rate*t[k])for n,t in zip(ns,ts)]
  N=sum(n[k] for n,k in zip(ns,choice));T=sum(t[k] for t,k in zip(ts,choice))
  nxt=N/T
  if abs(nxt-rate)<1e-10:break
  rate=nxt
 else:raise ArithmeticError
 assert abs(sum(max(n[k]-nxt*t[k] for k in options)for n,t in zip(ns,ts)))<1e-8
 return choice,nxt,N,T
def ev(z,name):return sum(t for tag,t in z['stages'] if tag==name)
def idx(x):return x['gpu'],x['key'],x['generated']
def where(h):
 g=Q[h['key']]
 return [g['entropy']+'_'+g['band'],g['band'],'all','GPU'+str(h['gpu'])+'_'+g['band']]
P={idx(v):v for v in lines('fork_points')}
F=lines('fork');FE=lines('fork_events')
assert len(F)==45*len(P) and len(FE)==15*len(P)
fg=grouped(F,'gpu','key','generated','k')
fe={idx(v)+(v['k'],):v for v in FE}
N={};T={};Tm={};events={}
for a,rec in P.items():
 i,key,pos=a;assert Q[key]['gpu']==i and rec['position']==Q[key]['n']+pos-1
 assert rec['plan'][0] in js('anchors')[key] and 0<=pos-rec['plan'][0]<16
 N[a]={};T[a]={};Tm[a]={};events[a]={}
 for k in S:
  r=fg[a+(k,)];e=fe[a+(k,)]
  assert len(r)==3 and {x['repeat'] for x in r}=={0,1,2} and not any(x['events']for x in r) and e['events']
  assert all(v['graph'] and v['verify_width']==k+1 and v['method']==f'fixed{k}' and v['prefix']==rec['prefix'] and v['wall_ns']>0 for v in r+[e])
  assert all(len({str(v[f]) for v in r+[e]})==1 for f in ['proposal_hash','delivery_hash','n','ring'])
  N[a][k]=e['n'];T[a][k]=avg(x['wall_ns'] for x in r)/1e9;Tm[a][k]=median(x['wall_ns'] for x in r)/1e9;events[a][k]=e
  assert 1<=e['n']<=k+1
 assert rec['L']==N[a][15]-1
 assert rec['equal_accept']==all(N[a][k]==1+min(k,rec['L'])for k in S)
correct['P2']=dict(anchors=len(P),full_kv_hash=sum(bool(u['prefix_kv']) for u in P.values()),timed=len(F),profile=len(FE),chain_match=sum(v['equal_chain'] for v in P.values()),accept_match=sum(v['equal_accept']for v in P.values()))
O=[];C=[];A=[];Ochoices=[];PR=js('prices')
cells=G+B+['all']+[f'GPU{i}_{g}'for g in B for i in [0,1]]
for g in cells:
 aa=[a for a,v in P.items() if g in where(v)]
 assert len(aa)>0
 ns=[N[a] for a in aa];ts=[T[a] for a in aa];ms=[Tm[a] for a in aa]
 fixed_rate=lambda k:sum(n[k] for n in ns)/sum(t[k]for t in ts)
 fastest=max(S,key=fixed_rate)
 for lo,hi in [(1,15),(1,8),(2,5)]:
  opts=range(lo,hi+1);best=max(opts,key=fixed_rate)
  ch,rate,count,elapsed=oracle(ns,ts,opts)
  cm,rm,_,_=oracle(ns,ms,opts)
  name=str(lo)+'-'+str(hi)
  O.append(dict(group=g,depths=name,anchors=len(aa),best_k=fastest,best_tps=fixed_rate(fastest),subset_best=best,subset_best_tps=fixed_rate(best),oracle_n=count,oracle_ms=1000*elapsed,oracle_tps=rate,vs_best_pct=change(rate,fixed_rate(fastest)),vs_subset_best_pct=change(rate,fixed_rate(best)),median_clock_sensitivity_pct=change(rm,max(sum(n[k]for n in ns)/sum(t[k]for t in ms)for k in S))))
  dist(ch,'prefix',g,'Oracle '+name)
  if g in B+['all']:
   for a,k in zip(aa,ch):Ochoices.append(dict(group=g,gpu=a[0],key=a[1],generated=a[2],depths=name,k=k,committed=N[a][k],ms=T[a][k]*1000))
 for k in S:
  ok=sum(n[15]>k for n in ns);prev=sum(n[15]>=k for n in ns)
  cost=avg(t[k] for t in ts)
  inc=avg((n[k]-n[k-1])for n in ns) if k>1 else None
  A.append(dict(group=g,depth=k,n=len(aa),accepted=ok,unconditional_pct=100*ok/len(aa),at_risk=prev,conditional_pct=100*ok/prev if prev else None,actual_delta_N=inc,mean_N=avg(n[k] for n in ns),tps=fixed_rate(k)))
  r=[events[a][k]for a in aa]
  def tm(stage):return avg(ev(x,stage)for x in r)
  C.append(dict(group=g,k=k,anchors=len(aa),tps=fixed_rate(k),mean_ms=cost*1000,delta_ms=1000*avg(t[k]-t[k-1]for t in ts) if k>1 else None,draft_ms=tm('draft_graph'),target_incl_ms=tm('target_verify'),target_forward_ms=tm('target_forward'),commit_ms=tm('commit'),sample_ms=tm('sample'),extend_ms=tm('draft_extend'),rho_delta_cost_tokens=PR[g]['M2']['rho']*avg(t[k]-t[k-1]for t in ts) if k>1 and g in B else None))
 if g in B:
  c=[avg(t[k] for t in ts) for k in S];slope=sum((i-8)*v for i,v in enumerate(c,1))/280
  intercept=avg(c)-8*slope;rho=fixed_rate(fastest);q=PR[g]['M2']
  assert math.isclose(rho,q['rho'],rel_tol=1e-11)
  assert all(abs((intercept+slope*k)*rho-q['charge'][k-1])<1e-10 for k in S)
  for d in ['M1','M2']:
   h=PR[g][d];assert all(abs((h['intercept_s']+h['slope_s']*k)*h['rho']-h['charge'][k-1])<1.e-11 for k in S)
save('T2_acceptance',A);save('T3_oracle',O);save('T4_cost',C);save('T3_chosen',Ochoices)
summary['oracle']=[v for v in O if v['group'] in B+['all'] and v['depths']=='1-15']
print('P2',[(r['group'],r['best_k'],round(r['vs_best_pct'],3))for r in summary['oracle']])
if not (D/'ctrl.jsonl').exists():sys.exit()


ctrl=lines('ctrl');cd=lines('ctrl_events')
assert len(ctrl)==24*len(P) and len(cd)==2*len(P) and len(lines('ctrl_points'))==len(P)
for z in lines('ctrl_points'):
 a=idx(z)
 for f in ('prefix','seed_hash','state','position'):assert z[f]==P[a][f]
clock=grouped(ctrl,'gpu','key','generated','method')
M=['linear11','linearM211']
details=[];ct=[];fore=[];same_count={}
for a,y in clock.items():
 m=a[-1];point=a[:3];b=P[point]['group'];k=y[0]['k']
 assert len(y)==12 and all(len({str(z[f]) for z in y})==1 for f in ('k','n','proposal_hash','delivery_hash','ring'))
 assert all(z['prefix']==P[point]['prefix'] and z['verify_width']==k+1 and z['graph'] and not z['events']for z in y)
 assert {z['repeat']for z in y}=={0,1,2}
 key=(point,m);u,=[z for z in cd if idx(z)==point and z['method']==m]
 assert all(u[f]==y[0][f] for f in ('k','n','delivery_hash','proposal_hash'))
 def meanvar(x):
  rows=[z for z in y if z['variant']==x];assert len(rows)==3
  return avg(z['wall_ns'] for z in rows)/1e6
 pl,seg,dev,on=[meanvar(x) for x in ['plain','segment','device','online']]
 same_count[key]=(k,u['n'])
 details.append(dict(gpu=point[0],key=point[1],generated=point[2],group=b,method=alias(m),k=k,n=u['n'],plain_ms=pl,segment_ms=seg,device_ms=dev,online_ms=on,ctrl_ms=on-seg,ctrl_pct=100*(on-seg)/on,segment_delta_ms=seg-pl,sync_wait_ms=avg(r['sync_ns'] for r in y if r['variant']=='online')/1e6,event_ctrl_ms=ev(u,'feature')+ev(u,'predict'),verify_ms=ev(u,'target_verify'),reads=u['reads'],commit_ms=ev(u,'commit')))
 assert len(u['forecast'])==len(u['decisions']) and len(u['forecast'])>0
 for j in [4,5,6]:
  for obs,q in zip(u['decisions'],u['forecast']):
   if obs!=1 and obs!=j-1:continue
   pay=PR[b][alias(m)]['marginal_tokens']
   dt=T[point][j]-T[point][j-1]
   fore.append(dict(group=b,method=alias(m),depth=j,obs=obs,p=q[j-1],linear=pay,covers=int(q[j-1]>=pay),raw_measured=PR[b]['M2']['rho']*dt,raw_covered=int(q[j-1]>=PR[b]['M2']['rho']*dt),extra=N[point][j]-N[point][j-1],chosen=int(k>=j)))
allocation=[]
for b in B:
 aa=[a for a in P if P[a]['group']==b]
 for m in M:
  rr=[v for v in details if v['group']==b and v['method']==alias(m)]
  assert len(rr)==len(aa)
  indices=[same_count[a,m][0] for a in aa]
  earned=[same_count[a,m][1] for a in aa]
  assert all(N[a][k]==n for n,a,k in zip(earned,aa,indices))
  gross_t=sum(T[a][k] for a,k in zip(aa,indices))
  rate=sum(earned)/gross_t
  baseline=max(sum(N[a][k]for a in aa)/sum(T[a][k]for a in aa)for k in S)
  h=tot(rr,'online_ms')/1000
  allocation.append(dict(group=b,method=alias(m),n=len(aa),same_as_fixed=sum(n==N[a][k] for n,a,k in zip(earned,aa,indices)),delivered=sum(earned),ideal_fixed_clock_tps=rate,vs_best_fixed_gross_pct=change(rate,baseline),segmented_online_tps=sum(earned)/h,vs_best_fixed_online_pct=change(sum(earned)/h,baseline),changed=sum(same_count[a,M[0]][0]!=same_count[a,M[1]][0] for a in aa)))
save('T4_allocation',allocation)
for (g,m),a in sorted(grouped(details,'group','method').items()):
 online=tot(a,'online_ms');cost=tot(a,'ctrl_ms')
 means={t:avg(v[t] for v in a) for t in ['k','n','plain_ms','segment_ms','device_ms','online_ms','ctrl_ms','segment_delta_ms','sync_wait_ms','event_ctrl_ms','verify_ms','reads','commit_ms']}
 ct.append(dict(group=g,method=m,prefixes=len(a),ctrl_pct=100*cost/online,**means))
 dist([r['k']for r in a],'prefix',g,m)
fr=[]
for (g,m,j,o),v in sorted(grouped(fore,'group','method','depth','obs').items()):
 fr.append(dict(group=g,method=m,j=j,seen=o,n=len(v),**{k:avg(x[k]for x in v) for k in ('p','linear','raw_measured','covers','raw_covered','extra','chosen')}))
save('T4_probe',details);save('T4_controller',ct);save('T4_forecasts',fr)
correct['controller']=dict(trials=len(ctrl),diagnostics=len(cd),changed_k=sum(same_count[a,M[0]][0]!=same_count[a,M[1]][0]for a in P))
binding=js('binding')
assert binding['only_charge_changed'] and all(v['M1']==v['M2'] and v['M1_charge']!=v['M2_charge'] and v['bindings']==14 for v in binding['bands'].values())
correct['same_frozen_heads']=True
summary['profile']=ct
summary['forecast']=[v for v in fr if v['seen']==1 and v['method']=='M2']
print('P3',correct['controller'])
if not (D/'confirm.jsonl').exists():sys.exit()
r4,s4=natural('confirm',64)
for (i,key),v in grouped(r4,'gpu','key').items():
 assert Q[key]['panel']=='confirm' and {r['method']for r in v}=={'ar',*M,'fixed'+str(fixed[v[0]['groupid']])}
 for r in v:r['name']=alias(r['method'])
for r in s4:r['band']=Q[r['key']]['band']
for (b,m),seq in grouped(s4,'band','method').items():
 if m in M:dist([v['k']for v in seq],'natural',b,alias(m))
for m in M:dist([v['k']for v in s4 if v['method']==m],'natural','all',alias(m))
save('T6_depth_distribution',hist)
ag=[];raw=[];cellrows=[]
def report_set(c,band,sub):
 rates={}
 for m in ['A1','Fixed','M1','M2']:
  u=[v for v in sub if v['name']==m]
  a=stats(u)
  steps=[z for z in s4 if (z['gpu'],z['key'],z['method']) in {(w['gpu'],w['key'],w['method'])for w in u}]
  if steps:a.update(reads_per_round=avg(len(t['decisions'])for t in steps),read_wait_ms=avg(t['sync_ns']for t in steps)/1e6)
  ag.append(dict(gpu=c,group=band,method=m,**a));rates[m]=a
 row=dict(gpu=c,group=band)
 for m,b in [('M2','Fixed'),('M1','Fixed'),('M2','M1'),('M2','A1')]:
  for field in ('decode_tps','end_tps'):
   row[m+'_'+b+'_'+field]=change(rates[m][field],rates[b][field])
 return row
for i in (0,1):
 for b in B:
  sub=[a for a in r4 if a['gpu']==i and a['group']==b];assert len(sub)==16
  cellrows.append(report_set(i,b,sub))
for g in G:report_set('both',g,[a for a in r4 if a['groupid']==g])
for (i,key),rows in sorted(grouped(r4,'gpu','key').items()):
 x={v['name']:v for v in rows}
 vals={m:stats([v]) for m,v in x.items()}
 a=rows[0];f=vals['Fixed']
 raw.append(dict(group=a['groupid'],gpu=i,key=key,selected=fixed[a['groupid']],output_tokens=a['output_tokens'],stop=a['finish'],input_sha256=a['input_sha256'],output_sha256=a['output_sha256'],**{m+'_'+field:z[field] for m,z in vals.items()for field in ('decode_tps','end_tps','ttft_ms')},m1_pct=change(vals['M1']['decode_tps'],f['decode_tps']),m2_pct=change(vals['M2']['decode_tps'],f['decode_tps']),m2_m1_pct=change(vals['M2']['decode_tps'],vals['M1']['decode_tps'])))
save('T5_adaptive',ag);save('T7_paired',raw)
bycost=[]
for band in B:
 for m,b in [('M1','Fixed'),('M2','Fixed'),('M2','M1')]:
  def param(i,z):return next(v for v in ag if v['gpu']==i and v['method']==z and v['group']==band)
  def quotient(field):return gm(param(i,m)[field]/param(i,b)[field]for i in range(2))
  assert abs(quotient('N')/quotient('wall_ms')-quotient('decode_tps'))<1e-10
  bycost.append(dict(group=band,method=m,control=b,**{key+'_change_pct':100*(quotient(key)-1)for key in ['k','N','wall_ms','verified','decode_tps','end_tps']},additional_ms=avg(param(i,m)['wall_ms']-param(i,b)['wall_ms']for i in range(2))))
save('T5_breakdown',bycost)
summary['natural_decomposition']=bycost
def mix(rows):
 return {f:100*(gm(1+x[f]/100 for x in rows)-1)for f in rows[0] if f.endswith('tps')}
pooled=mix(cellrows)
cross=dict(same=0,pairs=0)
for key,method in grouped(r4,'key','method'):
 v=[a for a in r4 if a['key']==key and a['method']==method];assert len(v)==2
 cross['pairs']+=1;cross['same']+=int(v[0]['output_sha256']==v[1]['output_sha256']and v[0]['finish']==v[1]['finish'])
wins=sum(gm(1+x['m2_pct']/100 for x in rr)>1 for rr in grouped(raw,'key').values())
for i in (0,1):cellrows.append(dict(gpu=i,group='both',**mix([x for x in cellrows if x['gpu']==i])))
for b in B:cellrows.append(dict(gpu='both',group=b,**mix([x for x in cellrows if x['group']==b])))
cellrows.append(dict(gpu='both',group='both',**pooled))
save('T5_relative_pct',cellrows)
def omission_ratio(exclude,m,b='Fixed'):
 vals=[]
 for i in (0,1):
  for band in B:
   def throughput(u):
    r=[v for v in r4 if v['gpu']==i and v['group']==band and v['key']!=exclude and v['name']==u]
    assert len(r) in (3,4)
    return tot(r,'decode_tokens')/tot(r,'decode_seconds')
   vals.append(throughput(m)/throughput(b))
 return 100*(gm(vals)-1)
assert abs(omission_ratio(None,'M2')-pooled['M2_Fixed_decode_tps'])<1e-9
loo=[]
for (key,),rr in sorted(grouped(raw,'key').items()):
 assert len(rr)==2 and sorted(t['gpu']for t in rr)==[0,1]
 loo.append(dict(key=key,group=rr[0]['group'],fixed_depth=rr[0]['selected'],m2_vs_fixed_pct=100*(gm(1+x['m2_pct']/100 for x in rr)-1),m1_vs_fixed_pct=100*(gm(1+x['m1_pct']/100 for x in rr)-1),m2_vs_m1_pct=100*(gm(1+x['m2_m1_pct']/100 for x in rr)-1),omit_M2_fixed_pct=omission_ratio(key,'M2'),omit_M1_fixed_pct=omission_ratio(key,'M1'),omit_M2_M1_pct=omission_ratio(key,'M2','M1')))
assert len(loo)==8
save('T7_questions',loo)
summary['leave_one_prompt_out_range_pct']={k:[min(x[k]for x in loo),max(x[k]for x in loo)]for k in loo[0] if k.startswith('omit_')}
correct['cross_gpu']=cross;correct['unique_development']=len(Q)
assert len(Q)==16 and len({v['input_sha256'] for v in Q.values()})==16
assert len({v['key']for v in screen})==len({v['key']for v in r4})==8
assert {v['key']for v in screen}.isdisjoint(v['key']for v in r4)
correct['natural']={'requests':len(screen)+len(r4),'ar':correct['screen']['ar']+correct['confirm']['ar'],'comparisons':correct['screen']['matched']+correct['confirm']['matched'],'distinct_confirmation_questions':8}
summary['wins']=wins;summary['combined']=pooled;summary['cells']=cellrows
print('P4',pooled,'wins',wins)


# Same prompt, card and decoder. Prior 9B output content may differ.
z9=js('9b_rounds')
old=[]
for band in B:
 for panel,m,qsteps in [('screen','fixed15',sy1),('confirm','linear11',s4)]:
  for model in ('9B','4B'):
   if model=='9B':
    seq=[s for r in z9 if r['method']==m and Q[r['key']]['panel']==panel and Q[r['key']]['band']==band and (panel=='confirm' or Q[r['key']]['gpu']==r['gpu']) for s in r['complete_steps'] if s[2]==s[1]+1]
   else:
    seq=[[r['k'],r['accepted'],r['after']-r['before'],len(r['decisions']),0,r['wall_ns'],r['sync_ns']]for r in qsteps if r['method']==m and Q[r['key']]['band']==band and r['after']-r['before']==r['accepted']+1]
   old.append(dict(model=model,band=band,method=m,rounds=len(seq),k=avg(x[0]for x in seq),L=avg(x[1]for x in seq),N=avg(x[2]for x in seq),ge4=100*avg(x[1]>=4 for x in seq),ge6=100*avg(x[1]>=6 for x in seq),ge8=100*avg(x[1]>=8 for x in seq),reads=avg(x[3]for x in seq),host_wait_inclusive_ms=avg(x[6]for x in seq)/1e6))
save('T8_compare9',old)
shards=js('shard_check')
assert len(shards)==28 and all(v['finite_unchanged'] and not v['new_nonfinite'] for v in shards)
correct['split_kv']=dict(cases=len(shards),old_nonfinite_rows=sum(len(v['old_nonfinite_rows'])for v in shards),new_nonfinite=0,maximum_relative_L2=max(v['rel_l2']for v in shards))
runs=js('runs')
ledger=js('ledger')
assert {z['job'] for z in ledger if z['included']}==set(runs)
assert all(z['exit_code']==0 for z in ledger if z['included'])
correct['attempts']=dict(included=len(runs),excluded=[z['job']for z in ledger if not z['included']],failed=[z['job'] for z in ledger if z['exit_code']!=0])
expect=list(range(2,17));spec=[v for v in runs.values() if v['suite']=='online']
for a in [*screen,*r4,*short]:
 f,=[v for n,v in runs.items() if v['protocol']==a['protocol']]
 assert f['actual_max_new_tokens']==a['limit'] and f['natural_stop'] and f['seed']==1
 assert f['p0']['device']==a['gpu'] and [a['key'],a['method'],0] in f['executions']
for v in runs.values():
 assert v['sglang']=='0.5.19' and v['physical']['state_kv_dtype']=='torch.bfloat16'
 assert v['physical']['buffers']['temporal']['shape']==[24,2,32,128,128] and v['physical']['buffers']['temporal']['dtype']=='torch.float32' and v['physical']['ring_length']==32
for v in spec:
 assert v['draft']['dtype']=='torch.bfloat16' and v['graphs']['widths']==v['graphs']['extend']==expect
 assert v['graphs']['target']==32 and v['parity']['passed']
assert len({v['mtp_digest']for v in spec})==1
assert len(js('mtp'))==15
assert all(js('checks'+str(i))['eager-graph']['pass_all']for i in (0,1))
correct['MTP']=dict(matched_tensors=15,unique_checksums=1,verified_spec_engines=len(spec))
put('correctness.json',correct);put('metrics.json',summary)
put('manifest.json',dict(model=js('model'),base_commit='c8033f6d3c70f5c4fac4a06613111e172de2b8a9',runtime='gdn_mtp_p1_20261218_1557/formal',dataset='SPEED-Bench v1.1',revision='fa4e669bee2a4393c56aa8ed05a7c667897f9590',ids=Q,hardware='2 x NVIDIA GeForce RTX 4090',tp=1,batch=1,thinking=False,temperature=0,top_k=1,top_p=1,seed=1,ring=32,splits=32,max_depth=15,screen_max=512,confirm_max=1024,independent_questions=16,initial=8,confirmation=8,price=PR,best_fixed=fixed,runs='data/runs.json',outputs='data/',id='gdn_4b_transfer_20261221_2040'))
print('Independent audits passed')
