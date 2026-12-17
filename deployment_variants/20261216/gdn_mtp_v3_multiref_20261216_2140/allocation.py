"""Equal-budget mechanism (actual fixed-depth lookup), and same-action timing controls."""
from panel_stats import *
allocators=['lean','double','v3','svip-tuned']
def allocation(data):
 rows=[];checks=[];total=[];vs=[]
 # Each prefix is a measured lookup vector; do not substitute min(k,L) for it.
 for (g,key,src,i),v in groupby(data,'group','key','source','rep').items():
  mat=[]
  for (j,),p in sorted(groupby(v,'plan').items()):
   d={x['m']:x for x in p};assert set(d)==set(arms)
   fx=[d[m]for m in fixed]
   wide=fx[-1]
   same_c=all(t['cand']==wide['cand'][:1+t['k']] for t in fx)
   same_o=all(t['out']==wide['out'][:t['n']] for t in fx)
   same_l=all(t['n']==min(wide['n'],t['k']+1) for t in fx)
   terminal=any(t['clip'] or any(tok in (248044,248046) for tok in t['out']) for t in p)
   for m in allocators:
    x=d[m];y=fx[x['k']-1]
    audit=dict(group=g,key=key,source=src,rep=i,plan=j,m=m,k=x['k'],terminal=terminal,cand_across=same_c,out_across=same_o,common_L=same_l,same_candidate=x['cand']==y['cand'],same_out=x['out']==y['out'],common=x['common'],n=x['n'],lookup_n=y['n'])
    checks.append(audit);mat.append((audit,x,np.array([[z['n'],z['t']]for z in fx])))
  for m in allocators:
   for scope in ('strict','fixed_consistent','non_terminal','all','all_common'):
    good=[]
    for a,x,y in mat:
     if a['m']!=m:continue
     if scope in ('strict','fixed_consistent','non_terminal') and a['terminal']:continue
     if scope in ('strict','fixed_consistent') and not(a['cand_across']and a['out_across']and a['common_L']):continue
     if scope=='strict' and not(a['same_candidate']and a['same_out']):continue
     if scope=='all_common' and not a['common']:continue
     good.append((x,y))
    if not good:continue
    x,y=zip(*good);lookup=np.stack(y);depth=np.array([t['k'] for t in x]);num=len(x);K=int(depth.sum());q,r=divmod(K,num)
    uniform=np.zeros(15);uniform[q-1]=1-r/num
    if r:uniform[q]=r/num
    shuf=lambda d:np.bincount(d-1,minlength=15)/len(d)
    perm=np.tile(shuf(depth),(num,1));local=np.zeros_like(perm)
    for j in range(0,num,4):local[j:j+4]=shuf(depth[j:j+4])
    selected=np.eye(15)[depth-1]
    rec={'online':np.array([[u['n'],u['t']]for u in x]).sum(0)}
    for method,weights_k in [('known',selected),('equal',np.tile(uniform,(num,1))),('shuffle',perm),('local4',local)]:
     assert abs((weights_k@np.arange(1,16)).sum()-K)<1e-8 and np.allclose(weights_k.sum(1),1)
     rec[method]=(lookup*weights_k[:,:,None]).sum((0,1))
    for method,(n,t) in rec.items():rows.append(dict(group=g,key=key,source=src,rep=i,m=m,scope=scope,mode=method,points=num,single=int(num==1),K=K,n=n,t=t))
 for (g,m,scope),v in groupby(rows,'group','m','scope').items():
  block=groupby(v,'mode');ag={}
  for (method,),b in block.items():
   p=sum(x['points']for x in b);k=sum(x['K']for x in b);n,t=np.sum([[x['n'],x['t']]for x in b],0)
   total.append(dict(group=g,m=m,scope=scope,mode=method,prompts=len(groupby(b,'key')),blocks=len(b),single=sum(x['single']for x in b),points=p,drafts=k,N=n,T=t,depth=k/p,commit=n/p,ms=t/p*1000,tps=n/t))
   ag[method]=np.stack([np.sum([[x['n'],x['t'],x['points']]for x in z],0)for _,z in sorted(groupby(b,'key').items())])
  for a,h in [('online','known'),('known','equal'),('known','shuffle'),('known','local4'),('online','equal'),('online','shuffle'),('online','local4')]:
   va,vb=ag[a],ag[h];assert np.array_equal(va[:,2],vb[:,2])
   sd=pairs(va[:,:2],vb[:,:2]);w=weights(len(va));den=w@va[:,2]
   for j,name,f in [(0,'n',1),(1,'ms',1000)]:
    z=(va[:,j]-vb[:,j])*f;sd[name+'_diff']=z.sum()/va[:,2].sum();sd[name+'_lo'],sd[name+'_hi']=interval((w@z)/den)
   vs.append(dict(group=g,m=m,scope=scope,a=a,b=h,**sd))
 save('P2_checks',checks);save('P2_budget',rows);save('P2_allocation',total);save('P2_pairs',vs)
def timing():
 load('cost'); log=[];report=[];diffs=[];stages=[];action=[]
 modes=['plain','segment','empty','device','online']
 for p in folders('cost'):
  for f in (p/'cross').glob('*.json'):
   b=read(f);assert len(b['rows'])==120
   for (m,rep),t in groupby(b['rows'],'method','repeat').items():
    assert set(r['variant']for r in t)==set(modes) and len(t)==5
    exact=all(r['equal']for r in t)
    for r in t:
     base=dict(group=b['group'],key=b['key'],plan=b['plan'][0],generated=b['generated'],device=b['device'],prefix=b['prefix'],m=m,rep=rep,mode=r['variant'],k=r['k'],n=r['n'],checks=len(r['recorded_moves']),reads=r['reads'],actions=r['recorded_moves'],sync_ms=r['sync_ns']/1e6,ms=r['wall_ns']/1e6,exact=exact,same=r['equal'])
     assert r['events']==(rep==3)
     if rep==3:
      for name,ms in r['stages']:stages.append(dict(**base,stage=name,gpu_ms=ms))
     else:log.append(base)
 for (g,m),v in groupby(log,'group','m').items():
  for (mode,),q in groupby(v,'mode').items():
   valid=[x for x in q if x['exact']]
   if not valid:continue
   report.append(dict(group=g,m=m,mode=mode,pts=len(q)//3,keys=len(groupby(q,'key')),valid=len(valid),mismatch=len(q)-len(valid),ms=np.mean([x['ms']for x in valid]),sync_ms=np.mean([x['sync_ms'] for x in valid]),checks=np.mean([x['checks']for x in valid])))
  for x,y in [('segment','plain'),('empty','segment'),('device','segment'),('online','device'),('online','segment'),('online','plain')]:
   q=groupby([r for r in v if r['mode'] in (x,y) and r['exact']],'key','plan','rep')
   buf=[]
   for k,z in q.items():
    a,b=[next(t for t in z if t['mode']==j) for j in (x,y)]
    buf.append(dict(key=k[0],diff=a['ms']-b['ms'],count=a['checks']))
   if not buf:continue
   t=np.array([[sum(r['diff']for r in s),len(s),sum(r['count']for r in s)] for _,s in groupby(buf,'key').items()])
   W=weights(len(t));all_=W@t
   row=dict(group=g,m=m,a=x,b=y,keys=len(t),reps=len(buf))
   for j,label in [(1,'per_round_ms'),(2,'per_check_ms')]:
    valid=all_[:,j]>0
    if not valid.any():continue
    row[label]=t[:,0].sum()/t[:,j].sum();row[label+'_lo'],row[label+'_hi']=interval(all_[valid,0]/all_[valid,j])
   diffs.append(row)
 save('P2_time_raw',log);save('P2_gpu_events',stages);save('P2_time',report);save('P2_delta',diffs)
def swap(old,new):
 res=[]
 for (g,m),a in groupby(new,'group','m').items():
  match=lambda x:(x['source'],x['key'],x['plan'],x['rep'])
  d={match(x):x for x in old if x['m']==m and x['group']==g}
  b=[d[match(x)]for x in a]
  assert all(u['device']!=v['device'] and u['prefix']==v['prefix']for u,v in zip(a,b))
  res.append(dict(group=g,m=m,starts=len(a)//3,equal=sum(u['out']==v['out']and u['k']==v['k']for u,v in zip(a,b)),rows=len(a),**pairs_point(nt(a),nt(b))))
 save('P2_swap',res)
if __name__=='__main__':
 s=load('main');allocation(s);swap(s,load('swap'));timing()
