from statlib import *
def process(d,phase):
 closed=phase=='closed';n=16 if closed else 32
 m=index(d);seq={t['seq']:t for t in stream(d/(phase+'_rounds.jsonl.gz'))}
 rec=rows(d/(phase+'_requests.csv'));results=[]
 assert len(seq)==len(rec)
 methods=sorted(set(r['method'] for r in rec))
 assert len(rec)==2*n*len(methods)
 for x in rec:
  for k in 'n length rounds peak reserved a1_equal rep seq ttft_ns total_ns decode_ns decode_n fold'.split():x[k]=int(x[k])
  v=seq[x['seq']];a=x['method'];tt=v['data']
  assert [x[t] for t in ['key','rep','method']]==[v[t] for t in ['key','rep','method']]
  assert x['a1_equal']==1 and x['decode_n']==x['n']-1 and x['decode_ns']==x['total_ns']-x['ttft_ns']
  proposed=accepted=pos=calls=clips=0;counts=Counter()
  for i,(before,k,w,l,shown,draft,commit,split,actions) in enumerate(tt):
   assert before==pos+1 and w==k+1 and 1<=shown<=l+1<=w and commit==1 and split==16
   if a in ('Native2','P2'):assert k==2 and not actions and draft==1
   else:
    h=1 if a=='DF0' else 2
    assert actions==[[h,k-h,k]] and k in (h,h+1)
   accepted+=l;proposed+=k;pos+=shown;calls+=len(actions);clips+=shown<l+1;counts[k]+=1
  assert pos==x['decode_n'] and len(tt)==x['rounds'] and clips<=1
  x.update(proposed=proposed,accepted=accepted,calls=calls,clipped=clips,k1=counts[1],k2=counts[2],k3=counts[3],decode_tps=1e9*pos/x['decode_ns'],e2e_tps=1e9*x['n']/x['total_ns'])
  results.append(x)
 results.sort(key=lambda r:r['seq']);keys=group(results,lambda x:x['key'])
 assert len(keys)==n
 assert [r['seq'] for r in results]==list(range(len(rec)))
 h=len(rec)//2
 for i,a in enumerate(results[:h]):
  b=results[-1-i];assert (a['method'],a['key'],a['rep'],b['rep'])==(b['method'],b['key'],1,2)
 for k,rs in keys.items():
  assert len(set((x['input_sha'],x['output_sha'],x['end']) for x in rs))==1
  assert len(set((x['rep'],x['method']) for x in rs))==len(rs)==2*len(methods)
 write(d/(phase+'_verified.csv'),results)
 main=[];details=[];paired=[]
 for band,rs in sorted(group(results,lambda x:x['band']).items(),reverse=True):
  base='P2' if closed else 'Native2'
  for slice_key in ('all','entropy','fold','rep','key'):
   for slice_name,s in group(rs,lambda x:x.get(slice_key,'total')).items():
    by=group(s,lambda x:x['method'])
    def measure(mm):
     ys=by[mm]
     cols='n total_ns decode_n decode_ns ttft_ns rounds proposed accepted calls k1 k2 k3'.split()
     if slice_key=='all':
      v,bs=vec(m,ys,*cols)
      tps=1e9*bs[2]/bs[3];etps=1e9*bs[0]/bs[1]
     else:v=np.array([sum(x[c] for x in ys) for c in cols],dtype=float);tps=etps=None
     n,wall,cnt,ns,ttft,rd,pr,l,c,k1,k2,k3=v
     row=dict(band=band,method=mm,prompts=len(set(r['key'] for r in ys)),requests=len(ys),tokens=int(n),decode_tokens=int(cnt),decode_s=ns/1e9,decode_tps=cnt*1e9/ns,e2e_tps=n*1e9/wall,ttft_ms=ttft/len(ys)/1e6,latency_ms=wall/len(ys)/1e6,ms_round=ns/rd/1e6,rounds=int(rd),proposed=int(pr),accepted=int(l),accepted_round=l/rd,delivered_round=cnt/rd,accept_pct=100*l/pr,k1_pct=100*k1/rd,k2_pct=100*k2/rd,k3_pct=100*k3/rd,calls_round=c/rd,calls_1k=1000*c/cnt,peak_alloc_GiB=max(z['peak'] for z in ys)/2**30,peak_reserved_GiB=max(z['reserved'] for z in ys)/2**30,mean_clock_MHz=float(np.mean([float(y[k+'_sm']) for k in ('pre','post') for y in ys])),mean_temp_C=float(np.mean([float(y[k+'_temp']) for k in ('pre','post') for y in ys])),EOS=sum(r['end']=='stop' for r in ys),clips=sum(r['clipped'] for r in ys),reference_equal=len(ys))
     return row,tps,etps
    computed={mm:measure(mm) for mm in methods}
    ref,rt,re=computed[base]
    for mm,(r,st,se) in computed.items():
     r.update(baseline=base,gain=result(r['decode_tps'],ref['decode_tps']),e2e_gain=result(r['e2e_tps'],ref['e2e_tps']))
     if slice_key=='all':
      add_ci(r,'gain',result(st,rt));add_ci(r,'e2e_gain',result(se,re))
      add_ci(r,'decode_tps',st);add_ci(r,'e2e_tps',se)
      for other,(oo,ot,oe) in computed.items():
       if other!=mm:
        lo,hi=ci(result(st,ot))
        paired.append(dict(band=band,method=mm,baseline=other,gain=result(r['decode_tps'],oo['decode_tps']),low=lo,high=hi,stable=lo>0))
      main.append(r)
     else:details.append(dict(by=slice_key,value=slice_name,**r))
 write(d/('T8_online.csv' if closed else 'T1_natural.csv'),main)
 write(d/(phase+'_groups.csv'),details);write(d/(phase+'_pairs.csv'),paired)
 print(table(main,dict(band='输入',method='方法',requests='请求',decode_tps='tok/s',gain='增益%',gain_low='下界',gain_high='上界',e2e_tps='整题',e2e_gain='整题增益%',accepted_round='接受',delivered_round='交付')))
if __name__=='__main__':process(Path(sys.argv[1]),sys.argv[2])
