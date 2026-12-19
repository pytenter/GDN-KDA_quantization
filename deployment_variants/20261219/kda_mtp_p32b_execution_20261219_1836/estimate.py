from statlib import *
from cause import audit
def report(d):
 m=index(d);zs=audit(d,'opt')
 raw=[];agg=[];rank=[];stat=[];cost=[];sets=[];sub=[];oracle=[]
 for z in zs:
  base={a:z[a] for a in ('key','turn','pos','prefix_sha','fold','entropy')}
  tt=[t for t in z['branches'] if t['kind']=='wall']
  by=group(tt,lambda x:x['policy'])
  assert set(by)>={'Native2','P1','P2','P3','EF1','EF2','OF1','OF2','DF0'}
  assert all(len(v)==len(set(x['rep'] for x in v))==3 for v in by.values())
  for v,vals in by.items():
   vals.sort(key=lambda r:r['rep'])
   k=vals[0]['k'];p=by['P'+str(k)] if v!='Native2' else vals
   p=sorted(p,key=lambda r:r['rep'])
   ctrl=[]
   for x,ref in zip(vals,p):
    assert x['raw_hash']==ref['raw_hash'] and x['N']==ref['N'] and x['k']==k and ref['rep']==x['rep']
    a=(x['wall_ns']-ref['wall_ns'])/1e3;ctrl.append(a)
    raw.append(dict(**base,method=v,k=k,L=x['L'],N=x['N'],rep=x['rep'],slot=x['slot'],ns=x['wall_ns'],preset_ns=ref['wall_ns'],overhead_us=a))
   agg.append(dict(**base,method=v,k=k,L=x['L'],N=x['N'],utility=vals[0].get('value'),us=sum(x['wall_ns'] for x in vals)/3000,preset_us=sum(x['wall_ns'] for x in p)/3000,delta=sum(ctrl)/3,n=1))
 write(d/'replay_wall.csv',raw);write(d/'replay_prefix.csv',agg)
 y=group(agg,lambda x:x['method']);clusters={}
 for v,vv in y.items():
  assert len(vv)==124
  a,b=vec(m,vv,'N','us','preset_us','delta','n')
  clusters[v]=a,b
 def r(a,free=False):return 1e6*a[0]/a[2 if free else 1]
 for v,vv in y.items():
  a,b=clusters[v];k=Counter(x['k'] for x in vv)
  row=dict(method=v,prompts=16,starts=len(vv),k1_pct=100*k[1]/len(vv),k2_pct=100*k[2]/len(vv),k3_pct=100*k[3]/len(vv),N=int(a[0]),triplicate_N=int(a[0]*3),total_us=a[1],ms_round=a[1]/a[4]/1e3,overhead=a[3]/a[4],free_tps=r(a,True),net_tps=r(a))
  for ref in ['P2','DF0','Native2']:
   aa,bb=clusters[ref]
   row['vs_'+ref]=result(r(a),r(aa))
   row['budget_'+ref]=(a[0]*1e6/r(aa)-a[2])/a[4]
   add_ci(row,'vs_'+ref,result(r(b),r(bb)))
  row['budget_pct1']=(a[0]*1e6/r(clusters['P2'][0])/1.01-a[2])/a[4]
  add_ci(row,'net_tps',r(b));add_ci(row,'overhead',b[3]/b[4])
  for what in ['all',1,2,3]:
   data=[e['delta'] for e in vv if e['k']==what or what=='all']
   if not data:continue
   su=dict(method=v,k=what,prefixes=len(data),**dict(zip(['mean_us','median_us','p95_us'],stats(data))))
   if what=='all':
    row['median_us']=su['median_us'];row['p95_us']=su['p95_us']
   else:row['k'+str(what)+'_us']=su['mean_us']
   cost.append(su)
  for j in (1,2,3):row.setdefault('k'+str(j)+'_us',None)
  stat.append(row)
 for f in ['fold','entropy','key']:
  for label,vals in group(agg,lambda r:r[f]).items():
   base=[x for x in vals if x['method']=='P2']
   def ratio(xs):return sum(x['N'] for x in xs)*1e6/sum(x['us'] for x in xs)
   for name,v in group(vals,lambda t:t['method']).items():
    sub.append(dict(by=f,value=label,method=name,prompts=len({x['key'] for x in v}),count=len(v),N=sum(x['N'] for x in v),total_us=sum(x['us'] for x in v),net_tps=ratio(v),vs_P2=result(ratio(v),ratio(base))))
 for v in y:
  for ref in y:
   if v==ref:continue
   a,b=clusters[v];aa,bb=clusters[ref]
   lo,hi=ci(result(r(b),r(bb)))
   sets.append(dict(method=v,baseline=ref,pct=result(r(a),r(aa)),low=lo,high=hi))
 # Fractional programming, one feasible set per prefix. Optimistic envelope only.
 for pool in [('P2','P3'),('P1','P2','P3')]:
  rate=0.
  for _ in range(100):
   sel=[max(cs,key=lambda t:t['N']-rate*t['us']) for cs in zip(*(y[n] for n in pool))]
   assert all(len({x['prefix_sha'] for x in cs})==1 for cs in zip(*(y[n] for n in pool)))
   new=ratio(sel)/1e6
   if abs(new-rate)<1e-13:break
   rate=new
  oracle.append(dict(pool='+'.join(pool),ex_post_tps=1e6*new,over_P2=result(1e6*new,r(clusters['P2'][0])),N=sum(t['N'] for t in sel),total_us=sum(t['us'] for t in sel)))
 write(d/'T7_replay.csv',stat);write(d/'T6_cost.csv',cost);write(d/'replay_pairs.csv',sets);write(d/'replay_groups.csv',sub);write(d/'oracle.csv',oracle)
 gate=read(d/'decision.json')
 assert [k for k in ['OF1','OF2'] if r(clusters[k][0])>r(clusters['P2'][0])]==gate['eligible']
 print(table(stat,dict(method='策略',N='N',overhead='开销',free_tps='零开销',net_tps='实测',vs_P2='比P2',vs_P2_low='下界',vs_P2_high='上界',vs_DF0='比DF0')))
if __name__=='__main__':report(Path(sys.argv[1]))
