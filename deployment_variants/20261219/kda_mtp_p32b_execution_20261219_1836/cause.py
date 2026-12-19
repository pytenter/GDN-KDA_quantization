"""Controller interventions. Each cluster contains all treatments, depths and repeats."""
from statlib import *
def audit(d,phase):
 old={a['prefix_sha']:a for a in stream(d/'branch_branches.jsonl.gz')} if (d/'branch_branches.jsonl.gz').exists() else {}
 data=list(stream(d/(phase+'_branches.jsonl.gz')))
 strict=[x for x in data if x['strict']]
 assert all(x['strict']==(x['remaining']>4) for x in data)
 assert len(strict)==124 and len(data)==len(set(x['prefix_sha'] for x in data))==126 and len(set(x['key'] for x in data))==16
 return strict
def effect(d):
 m=index(d);sets=audit(d,'probe');details=[];lines=[];effects=[];t4=[]
 for z in sets:
  meta={k:z[k] for k in ('key','turn','pos','prefix_sha','entropy','fold')}
  wall=[r for r in z['branches'] if r['kind']=='wall']
  timeline=[r for r in z['branches'] if r['kind']=='line']
  assert len(wall)==54 and len(timeline)==18
  by={(x['policy'],x['rep'],x['arm'],x['forced']):x for x in wall};assert len(by)==54
  for x in wall:
   k=x['k'];p=x['policy'];a=x['arm'];rep=x['rep']
   ref=by[p,rep,'A',k];assert ref['N']==x['N'] and ref['raw_hash']==x['raw_hash']
   details.append(dict(**meta,policy=p,rep=rep,arm=a,k=k,slot=x['slot'],N=x['N'],L=x['L'],wall_ns=x['wall_ns'],baseline_ns=ref['wall_ns'],overhead_us=(x['wall_ns']-ref['wall_ns'])/1e3))
  for x in timeline:
   t=x['timeline'];h=t['host_us'];g=t['stream_us'];a=x['arm'];k=x['k']
   end='done3' if k==3 else 'scored' if 'scored' in g else 'done2'
   sub=lambda u,v:g[u]-g[v]
   row=dict(**meta,policy=x['policy'],arm=a,k=k,wall=x['wall_ns']/1000,mtp2=sub('done2','step2'),mtp3=sub('done3','step3') if k==3 else 0,feature=sub('head','feature') if 'head' in g else 0,predict=sub('scored','head') if 'head' in g else 0,host_block=h.get('returned',0)-h.get('read',0),apply=h['build']-h['switch'],build=h['built']-h['build'],prep=h['ready']-h['prepare'],cpu_all=h['launch']-h['switch'],submit=h['replayed']-h['launch'],to_launch=h['launch']-h.get('returned',h['done2']),stream_gap=sub('launch',end),after_score=sub('read_done','scored' if 'scored' in g else 'done2') if 'read_done' in g else 0,verify=sub('replayed','launch'),accept=sub('sampled','accept'),commit=sub('committed','commit'),verify_end=sub('verified','launch'),extend=sub('extended','verified'),seed=sub('seed','extended'))
   lines.append(row)
 write(d/'forced_wall.csv',details);write(d/'timeline.csv',lines)
 for (p,k),xs in sorted(group(details,lambda x:(x['policy'],x['k'])).items()):
  for arm,ref in [('A','A'),('B','A'),('C','A'),('D','B'),('D','A'),('E','A'),('D','C')]:
   agg=[]
   for prefix,alts in group(xs,lambda x:x['prefix_sha']).items():
    acts=group(alts,lambda x:x['arm'])
    if arm not in acts:continue
    y=sorted(acts[arm],key=lambda x:x['rep']);r=sorted(acts[ref],key=lambda x:x['rep'])
    assert len(y)==len(r)==3
    agg.append(dict(key=y[0]['key'],wall=sum(x['wall_ns'] for x in y)/3000,delta=sum(b['wall_ns']-a['wall_ns'] for a,b in zip(r,y))/3000,n=1))
   a,b=vec(m,agg,'delta','n','wall')
   e=dict(policy=p,k=k,arm=arm,contrast=arm+'-'+ref,prompts=len(set(x['key'] for x in agg)),starts=len(agg),wall_us=a[2]/a[1],**dict(zip(['mean_us','median_us','p95_us'],stats([x['delta'] for x in agg]))))
   mask=b[1]>0;add_ci(e,'mean_us',b[0,mask]/b[1,mask]);effects.append(e)
 write(d/'T3_forced.csv',effects)
 for (p,k,a),ys in sorted(group(lines,lambda x:(x['policy'],x['k'],x['arm'])).items()):
  cols=list(ys[0]);cols=cols[cols.index('wall'):]
  t4.append(dict(policy=p,k=k,arm=a,n=len(ys),**{c:float(np.median([x[c] for x in ys])) for c in cols}))
 write(d/'T4_timeline.csv',t4)
 print(table(effects,dict(policy='策略',k='k',contrast='对照',starts='n',mean_us='均值',median_us='中位',p95_us='P95')))
 print(table([r for r in t4 if r['policy']=='EF2'],dict(k='k',arm='组',mtp2='第二',mtp3='第三',host_block='等',feature='特征',predict='分类',apply='切',build='建',prep='准备',cpu_all='CPU',stream_gap='间隔',verify='验证')))
 if (d/'probe_cupti.jsonl.gz').exists():cupti(d)
def cupti(d):
 r=[]
 for item in stream(d/'probe_cupti.jsonl.gz'):
  all_ev=item['events'];host=item['host']
  launch=[e for e in host if 'GraphLaunch' in e[-1]]
  copies=[(a,b) for a,b,cat,n in all_ev if n=='DtoH']
  r.append(dict(turn=item['turn'],k=item['k'],arm=item['arm'],graphs=len(launch),events=len(all_ev),read_copies=len(copies),d2h_us=sum(c[1] for c in copies),syncs=sum('Synchronize' in x[-1] for x in host)))
 write(d/'cupti.csv',r)
if __name__=='__main__':effect(Path(sys.argv[1]))
