"""Public CPU rebuild from redacted event rows. No inference libraries required."""
import numpy as np,sys,math,csv,json
from pathlib import Path
from collections import Counter,defaultdict
from src.shared import read,rows,write,stream,put,sha
names=['P2','DF0','OF1','Joint']
comparisons=[('Joint',x) for x in names[:3]]+[('DF0','P2'),('OF1','P2'),('OF1','DF0')]
def gain(v,w):return 100*(v/w-1)
def ci(x,alpha=.05):
 return list(map(float,np.quantile(x,[alpha/2,1-alpha/2])))
def totals(s):return {k:sum(x[k] for x in s) for k in ['N','ns','rounds','accept','proposal','calls','n1','n2','n3','tc','elapsed','extra_ns']}
def tps(t):return 1e9*t['N']/t['ns']
def reduce(s):
 r=totals(s);nr=r['rounds']
 return dict(**r,decode_tps=tps(r),ms=r['ns']/nr/1e6,e2e=1e9*r['tc']/r['elapsed'] if r['elapsed'] else '',
  delivery=r['N']/nr,accepted=r['accept']/nr,calls_round=r['calls']/nr,calls_1k=1000*r['calls']/r['N'],
  k1=100*r['n1']/nr,k2=100*r['n2']/nr,k3=100*r['n3']/nr,overhead_us=r['extra_ns']/nr/1000 if not r['elapsed'] else '')
def by(xs,key):
 d=defaultdict(list)
 for x in xs:d[x[key]].append(x)
 return d
def group_stats(xs):return {k:reduce(v) for k,v in by(xs,'method').items()}
def audit_action(m,obs,values,actions,k,gate,model,band):
 expect=[]
 if m[0]=='P':assert int(m[1:])==k and obs==values==actions==[] and not gate;return []
 assert m in names[1:]
 def value(j):
  x=obs[0]
  if j==1:f=[x];head='F0_1'
  else:
   y=obs[1];f=[y,x,math.log(x*y),min(x,y),.5*(x+y)];head='F1_2'
  h=model['models'][head];assert h['m']==j
  z=math.fsum([h['bias']]+[w*min(12,max(-12,(u-a)/s)) for u,a,s,w in zip(f,h['mean'],h['scale'],h['coef'],strict=True)])
  p=1/(1+math.exp(-z))
  q=model['cost'][band]['q'+str(j+1)]
  go=int(p>q)
  expect.append(([j,go,j+go],p,q))
  return go
 # Short circuit. In particular no obs[1] lookup follows a first-stage stop.
 if m=='OF1' or (value(1) and m=='Joint'):value(2)
 assert len(obs)==expect[-1][0][0] and len(values)==len(expect)
 assert actions==[a for a,p,q in expect] and actions[-1][2]==k
 assert gate==('O' if len(obs)==2 else None)
 diffs=[]
 for (a,p,q),v in zip(expect,values):
  assert abs(p-v)<5e-5 and (v>q)==(p>q)
  diffs.append((a[0],abs(p-v),abs(p-q)))
 return diffs
def parse(d,phase):
 meta={r['key']:r for r in rows(d/'inputs.csv')}
 bank=read(d/'short.json')
 replay=phase=='replay'
 band='32K' if replay else phase
 rec=rows(d/(phase+'_requests.csv'));gt=read(d/(phase+'_gate.json'))
 assert len(rec)==(16 if replay else 128)
 assert len(set(x['key'] for x in rec))==16
 refs={}
 for x in rec:
  key=x['key'];r=meta[key]
  assert x['input_sha']==r['ling_sha256'] and x['a1_equal']=='1' and x['band']==band and r['group'][5:]+'K'==band
  assert x['fold']==r['fold'] and x['entropy']==r['entropy']
  val=x['output_sha'],x['n'],x['end'];assert refs.setdefault(key,val)==val
  assert key in bank[r['fold']]['test'] and key not in bank[r['fold']]['train']
 errors=defaultdict(list);audited=Counter();out=[]
 def observe(key,m,k,a,o,v,g):
  for j,x,margin in audit_action(m,o,v,a,k,g,bank[meta[key]['fold']],band):
   errors[m,j].append((x,margin))
 def record(key,m,rep,N,ns,r,accept,proposal,calls,counts,tc=0,elapsed=0,extra=0,**kw):
  out.append(dict(key=key,entropy=meta[key]['entropy'],fold=int(meta[key]['fold']),method=m,rep=rep,N=N,ns=ns,rounds=r,accept=accept,proposal=proposal,calls=calls,n1=counts[1],n2=counts[2],n3=counts[3],tc=tc,elapsed=elapsed,extra_ns=extra,**kw))
 if replay:
  starts=set();prior={r['prefix_sha']:r for r in rows(d/'prior_actions.csv')}
  checks=[];prior_physical=0
  for source in ['replay_branches','smoke']:
   for z in stream(d/(source+'.jsonl.gz')):
    key=z['key'];h=z['prefix_sha'];assert z['ok']
    strict=z['strict'] and source!='smoke'
    if source!='smoke':
     assert h not in starts;starts.add(h)
     prior_physical+=z['physical_equal']
    ref={x['policy']:x for x in z['branches'] if x['kind']=='check'}
    assert len(ref)==6 and len(z['branches'])==(24 if strict else 6)
    j=ref['Joint'];u=ref['DF0'];f=ref['OF1']
    assert j['k']==(1 if u['k']==1 else f['k'])
    assert j['values']==u['values']+([] if u['k']==1 else f['values'])
    if strict:assert j['k']==int(prior[h]['joint'])
    for m,x in ref.items():
     preset=ref['P'+str(x['k'])]
     for field in 'chain score_sha accepted_logits state conv target_kv draft_kv next_seed L N raw_hash'.split():
      assert preset[field]==x[field]
     assert x['ref']['rel_l2']<1e-4
     checks.append(dict(source=source,key=key,prefix_sha=h,method=m,k=x['k'],relative_l2=x['ref']['rel_l2'],verified=1,physical_equal=z.get('physical_equal','')))
    wall={(x['rep'],x['policy']):x for x in z['branches'] if x['kind']=='wall'}
    assert len(wall)==18*int(strict)
    for x in z['branches']:
     m=x['policy'];k=x['k']
     assert x['launched']==x['width']==x['ext']==k+1 and x['L']+1==x['n']
     observe(key,m,k,x['actions'],x['obs'],x['values'],x['gate'])
     if x['kind']!='wall':continue
     assert all(x[t]==ref[m][t] for t in ['obs','values','actions','L','N','raw_hash'])
     pp=wall[x['rep'],'P'+str(k)]
     record(key,m,x['rep']+1,x['N'],x['wall_ns'],1,x['L'],k,len(x['actions']),Counter([k]),extra=x['wall_ns']-pp['wall_ns'],prefix_sha=h,pos=z['pos'],turn=z['turn'],slot=x['slot'],k=k)
  assert len(starts)==126 and len(out)==2232 and set(prior)=={r['prefix_sha'] for r in out}
  write(d/'state_audit.csv',checks)
  audited.update(physical_matches=prior_physical,physical_total=len(starts),effective_checks=len(checks),smoke=sum(x['source']=='smoke' for x in checks))
 else:
  req={int(x['seq']):x for x in rec}
  assert len(req)==len(set((x['key'],x['method'],x['rep']) for x in rec))==128
  for i in range(64):
   t,u=req[i],req[127-i]
   assert (t['key'],t['method'],t['rep'],u['rep'])==(u['key'],u['method'],'1','2')
  for s in stream(d/(phase+'_rounds.jsonl.gz')):
   x=req.pop(s['seq']);m=x['method'];key=x['key'];r=len(s['data']);pos=1
   assert s['method']==m and s['key']==key and int(x['rep'])==s['rep'] and r==int(x['rounds'])
   counts=Counter();L=calls=proposal=0
   for i,(before,k,w,l,n,draft,fold,split,a,o,v,g,launch) in enumerate(s['data']):
    assert before==pos and launch==w==k+1 and draft==fold==1 and split==16
    assert 0<=l<=k and n==min(int(x['n'])-pos,l+1) and n>=1
    observe(key,m,k,a,o,v,g)
    counts[k]+=1;pos+=n;L+=l;calls+=len(a);proposal+=k
   ns=int(x['total_ns'])-int(x['ttft_ns'])
   assert pos==int(x['n']) and ns==int(x['decode_ns']) and pos-1==int(x['decode_n'])
   record(key,m,s['rep'],pos-1,ns,r,L,proposal,calls,counts,tc=pos,elapsed=int(x['total_ns']),seq=s['seq'],end=x['end'],output_sha=x['output_sha'],ttft_ns=int(x['ttft_ns']),peak=int(x['peak']))
  assert not req
 write(d/(phase+'_measurements.csv'),out)
 diffs=[dict(method=k[0],stage=k[1],checks=len(v),max_probability_error=max(x[0] for x in v),min_threshold_gap=min(x[1] for x in v),wrong_actions=0) for k,v in sorted(errors.items())]
 write(d/(phase+'_cpu_predictions.csv'),diffs)
 if not replay:assert sum(x['checks'] for x in diffs)==gt['cpu_checks']
 audited.update(cpu_decisions=sum(x['checks'] for x in diffs),requests=len(rec),measurements=len(out))
 put(d/(phase+'_checks.json'),dict(audited))
 return out

def boot(xs):
 meta={x['key']:x['entropy'] for x in xs};ks=sorted(meta)
 rng=np.random.default_rng(321219)
 mat=np.zeros((10000,len(ks)),np.int16)
 for entropy in ['high','low']:
  col=[i for i,k in enumerate(ks) if meta[k]==entropy];assert len(col)==8
  mat[:,col]=rng.multinomial(len(col),[1/len(col)]*len(col),size=10000)
 return ks,mat.astype(float)
def stream_tables(d,phase,xs):
 replay=phase=='replay'
 ks,w=boot(xs)
 methods=names+(['P1','P3'] if replay else [])
 groups=group_stats(xs)
 metrics=[];sensitivity=[];pairs=[];detail=[];wins=[];subsets=[]
 for feature in ['key','rep','fold','entropy']:
  for label,subset in sorted(by(xs,feature).items()):
   subsets.append((feature,label,subset))
 for key in ks:subsets.append(('omit',key,[x for x in xs if x['key']!=key]))
 for f,l,sub in subsets:
  g=group_stats(sub)
  for m in methods:
   vals=g[m]
   detail.append(dict(by=f,label=l,method=m,**vals))
  for a,b in comparisons:
   sensitivity.append(dict(by=f,label=l,method=a,control=b,gain=gain(g[a]['decode_tps'],g[b]['decode_tps']),ns_change=g[a]['ns']-g[b]['ns'],delivered_change=g[a]['N']-g[b]['N']))
 blocks=by(xs,'key')
 scores={k:group_stats(blocks[k]) for k in ks}
 def ci_vec(m,col):return w@np.array([scores[k][m][col] for k in ks],float)
 speed={m:1e9*ci_vec(m,'N')/ci_vec(m,'ns') for m in methods}
 for m in methods:
  v=groups[m]
  lo,hi=ci(gain(speed[m],speed['P2']))
  r=dict(method=m,**v,vs_P2=gain(v['decode_tps'],groups['P2']['decode_tps']),low=lo,high=hi,vs_DF0=gain(v['decode_tps'],groups['DF0']['decode_tps']),vs_OF1=gain(v['decode_tps'],groups['OF1']['decode_tps']))
  r['tps_low'],r['tps_high']=ci(speed[m])
  if not replay:
   r['e2e_gain']=gain(v['e2e'],groups['P2']['e2e'])
   r['EOS']=sum(x['end']=='stop' for x in xs if x['method']==m)
   r['cap']=32-r['EOS']
   r['ttft_s']=sum(x['ttft_ns'] for x in xs if x['method']==m)/32e9
  metrics.append(r)
  wins.append({k:r[k] for k in ('method','rounds','n1','n2','n3','k1','k2','k3','accepted','delivery','calls','calls_round','calls_1k')})
 for a,b in comparisons:
  u,v=groups[a],groups[b]
  estimates=gain(speed[a],speed[b]);lo,hi=ci(estimates)
  lower,upper=ci(estimates,.05/3) if a=='Joint' else ('','')
  p=[r for r in sensitivity if r['method']==a and r['control']==b]
  q=[x['gain'] for x in p if x['by']=='key'];leave=[x['gain'] for x in p if x['by']=='omit']
  row=dict(method=a,control=b,gain=gain(u['decode_tps'],v['decode_tps']),low=lo,high=hi,corrected_low=lower,corrected_high=upper,wins=sum(y>0 for y in q),ties=q.count(0),losses=sum(y<0 for y in q),median_prompt=float(np.median(q)),extra_us_per_round=(u['ms']-v['ms'])*1000,extra_us_per_token=(u['ns']/u['N']-v['ns']/v['N'])/1000,omit_min=min(leave),omit_max=max(leave))
  if not replay:
   ur=ci_vec(a,'tc')/ci_vec(a,'elapsed');vr=ci_vec(b,'tc')/ci_vec(b,'elapsed')
   row['e2e_gain']=gain(u['e2e'],v['e2e']);row['e2e_low'],row['e2e_high']=ci(gain(ur,vr))
  pairs.append(row)
 write(d/(phase+'_groups.csv'),detail)
 write(d/(phase+'_sensitivity.csv'),sensitivity)
 write(d/(phase+'_pairs.csv' if replay else 'T5_'+phase+'.csv'),pairs)
 write(d/('T1_replay.csv' if replay else 'T2_'+phase+'.csv'),metrics)
 write(d/('replay_behavior.csv' if replay else 'T4_'+phase+'.csv'),wins)
 if not replay:
  write(d/('T3_'+phase+'.csv'),[dict(method=r['method'],early='ON' if r['method'] in ['DF0','Joint'] else 'OFF',third='ON' if r['method'] in ['OF1','Joint'] else 'OFF',decode_tps=r['decode_tps'],speedup=r['decode_tps']/groups['P2']['decode_tps'],low_x=1+r['low']/100,high_x=1+r['high']/100) for r in metrics])
 print(phase,[(r['method'],round(r['decode_tps'],3),round(r['vs_P2'],3)) for r in metrics])
def cost(d,xs):
 keys,w=boot(xs)
 idx=defaultdict(dict)
 for r in xs:idx[r['prefix_sha'],r['rep']][r['method']]=r
 data=[]
 for (p,i),g in sorted(idx.items()):
  j,f,a,b,one,three=[g[m] for m in ['Joint','OF1','DF0','P2','P1','P3']]
  early=a['k']==1;expand=f['k']==3
  baseline=one if early else f
  assert j['N']==baseline['N'] and j['k']==baseline['k']
  data.append(dict(key=j['key'],prefix_sha=p,rep=i,early=int(early),third=int(expand),actual_third=int(j['k']==3),joint=j['ns'],of1=f['ns'],df0=a['ns'],p2=b['ns'],proxy=baseline['ns'],extra=j['ns']-baseline['ns'],saving=f['ns']-baseline['ns'],net_saving=f['ns']-j['ns'],lost=f['N']-j['N'],Nj=j['N'],Nf=f['N'],Nd=a['N'],Nb=b['N'],third_gain=j['N']-a['N'],third_cost=j['ns']-a['ns'],extra_preset3=three['ns']-b['ns'],extra_preset1=b['ns']-one['ns'],time_interaction=j['ns']-a['ns']-f['ns']+b['ns'],controller_interaction=j['extra_ns']-a['extra_ns']-f['extra_ns'],delivery_interaction=j['N']-a['N']-f['N']+b['N']))
 write(d/'incremental_raw.csv',data)
 def agg(s):
  row=dict(n=len(s))
  for k in list(data[0])[3:]:row[k]=sum(x[k] for x in s)
  return row
 def calc(t):
  n=t['n']
  return dict(saved_us=t['saving']/n/1e3,actual_first_us=t['extra']/n/1e3,allowed_us=(t['Nj']*t['of1']/t['Nf']-t['proxy'])/n/1e3,net_saved_us=t['net_saving']/n/1e3,lost_N=t['lost']/n,extra_third_us=t['third_cost']/n/1e3,added_third=t['third_gain']/n,interaction_wall_us=t['time_interaction']/n/1e3,interaction_control_us=t['controller_interaction']/n/1e3,interaction_N=t['delivery_interaction']/n,proxy_tps=1e9*t['Nj']/t['proxy'],joint_tps=1e9*t['Nj']/t['joint'],df0_tps=1e9*t['Nd']/t['df0'],of1_tps=1e9*t['Nf']/t['of1'])
 allrows=[]
 for name,sub in [('all',data),('stop',[t for t in data if t['early']]),('continue',[t for t in data if not t['early']]),('extend',[t for t in data if t['actual_third']]),('stay2',[t for t in data if not t['early'] and not t['third']]),('early_and_would_extend',[t for t in data if t['early'] and t['third']])]:
  if not sub:continue
  a=agg(sub)
  allrows.append(dict(case=name,prompts=len(set(t['key'] for t in sub)),starts=len(sub)//3,**a,**calc(a)))
 write(d/'incremental.csv',allrows)
 b={k:agg([r for r in data if r['key']==k]) for k in keys}
 reps=calc({k:w@np.array([b[l][k] for l in keys],float) for k in b[keys[0]]})
 write(d/'incremental_ci.csv',[dict(metric=k,estimate=allrows[0][k],low=ci(v)[0],high=ci(v)[1]) for k,v in reps.items()])
def main(d):
 for phase in ['replay','32K','8K']:
  if not (d/(phase+'_gate.json')).exists():continue
  x=parse(d,phase)
  stream_tables(d,phase,x)
  if phase=='replay':cost(d,x)
if __name__=='__main__':main(Path(sys.argv[1]))
