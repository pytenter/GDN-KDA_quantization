"""Public tables from de-identified receipts. No model dependencies."""
from pathlib import Path
import sys,math,csv,json,statistics as st
from collections import Counter,defaultdict
import numpy as np
BANDS=('8K','32K')
ARMS=('Native3','Segmented3','C3','Q23','A','B','C','D','D0')
PRIMARY=[(x,'Native3') for x in ('Q23','A','B','C','D')]+[('D',x) for x in ('B','C','D0')]
def rd(p):
 with open(p,encoding='utf8',newline='') as f:return list(csv.DictReader(f))
def write(p,data):
 assert data
 tmp=p.with_suffix('.tmp')
 with open(tmp,'w',encoding='utf8',newline='') as f:
  x=csv.DictWriter(f,list(data[0]),lineterminator='\n');x.writeheader();x.writerows(data)
 tmp.replace(p)
def sumf(rows,k):return sum(int(z[k]) for z in rows)
def gain(p,r):return 100*(p/r-1)
def rate(rows,metric='decode'):
 n,w=('decode_n','decode_ns') if metric=='decode' else ('n','total_ns')
 return sumf(rows,n)*1e9/sumf(rows,w)
def natural(requests):
 assert len(requests)==1728 and len({(r['card'],r['key'],r['method'],r['rep']) for r in requests})==1728
 blocks=defaultdict(list);strata=defaultdict(set)
 for r in requests:
  blocks[r['card'],r['band'],r['method']].append(r)
  strata[r['band'],r['entropy'],r['fold']].add(r['key'])
 assert len(strata)==16 and all(len(g)==2 for g in strata.values())
 keys={};draws={};rng=np.random.default_rng(446)
 for b in BANDS:
  keys[b]=[x for j in sorted(strata) if j[0]==b for x in sorted(strata[j])]
  draws[b]=(rng.integers(0,2,(10000,8,2))+2*np.arange(8)[None,:,None]).reshape(10000,16)
 tables=[];per=[];rep=[];pairs=[];x={};bs={};single={}
 for card in 'AB':
  for b in BANDS:
   for m in ARMS:
    rows=blocks[card,b,m];assert len(rows)==48
    add=lambda c:sumf(rows,c)
    w=add('rounds');l=add('L');n=add('decode_n');rd=add('reads')
    assert sum(add(f'k{j}') for j in range(1,16))==w and rd==(0 if m in ARMS[:2] else w+add('b1')+add('b2'))
    for j in '123':
     sample=[z for z in rows if z['rep']==j];assert len(sample)==16
     rep.append(dict(card=card,band=b,method=m,rep=j,decode_tok_s=rate(sample),e2e_tok_s=rate(sample,'e2e'),
        **{f:sumf(sample,f) for f in ['rounds','decode_n','decode_ns','n','total_ns']}))
    tables.append(dict(card=card,band=b,method=m,requests=len(rows),decode_tok_s=rate(rows),e2e_tok_s=rate(rows,'e2e'),
      ttft_s=add('ttft_ns')/48e9,first_median_s=st.median(int(z['ttft_ns']) for z in rows)*1e-9,
      decode_n=n,decode_seconds=add('decode_ns')*1e-9,rounds=w,ms_per_round=add('decode_ns')/1e6/w,
      delivered_per_round=n/w,accepted_per_round=l/w,mean_k=add('proposed')/w,**{f'k{j}':add(f'k{j}') for j in range(1,16)},
      p1=100*add('k1')/w,p4plus=100*sum(add('k'+str(j)) for j in range(4,16))/w,p6plus=100*sum(add('k'+str(j)) for j in range(6,16))/w,p8plus=100*sum(add('k'+str(j)) for j in range(8,16))/w,p15=100*add('k15')/w,b1=add('b1'),b2=add('b2'),reads_per_round=rd/w,mean_lock_m=add('sum_m')/w,no_recheck_pct=100*add('single')/w,early_locked_pct=100*add('ahead')/w,reads=rd,reads_per_1k=1000*rd/n,crop=add('crop'),
      stop=sum(q['stop']=='stop' for q in rows),limit=sum(q['stop']=='length' for q in rows),matched=add('a1_match'),
      peak_MiB=max(int(r['peak']) for r in rows)/2**20))
    for metric,nt,tt in [('decode','decode_n','decode_ns'),('e2e','n','total_ns')]:
     index=card,b,m,metric
     mat=[]
     for key in keys[b]:
      sample=[z for z in rows if z['key']==key];assert sorted(q['rep'] for q in sample)==list('123')
      mat.append((sumf(sample,nt),sumf(sample,tt)))
     mat=np.asarray(mat,dtype=np.int64)
     v=mat[draws[b]].sum(1)
     x[index]=rate(rows,metric);single[index]=mat[:,0]/mat[:,1];bs[index]=v[:,0]/v[:,1]
  for m,r in dict.fromkeys(PRIMARY+[(a,b) for a in ARMS for b in ARMS[:2] if a!=b]+[('D','C3'),('D','A')]):
   for metric in ['decode','e2e']:
    ratios=[];dists=[];rat=[]
    for b in BANDS:
     i=card,b,m,metric;j=card,b,r,metric
     ratios.append(x[i]/x[j]);dists.append(bs[i]/bs[j])
     g=single[i]/single[j];rat.append(g)
     for key,v in zip(keys[b],g):
      per.append(dict(card=card,band=b,key=key,method=m,baseline=r,metric=metric,gain_pct=100*(v-1)))
    for b,gainx,sample,each in zip([*BANDS,'both'],[*ratios,math.sqrt(math.prod(ratios))],[*dists,np.sqrt(dists[0]*dists[1])],[*rat,np.concatenate(rat)]):
     ci=np.quantile(100*(sample-1),[.025,.975,.003125,.996875])
     pairs.append(dict(card=card,method=m,baseline=r,band=b,metric=metric,prompts=len(each),gain_pct=100*(gainx-1),
         lo95=ci[0],hi95=ci[1],wins=int((each>1).sum()),ties=int((each==1).sum()),losses=int((each<1).sum()),
         median_prompt_pct=100*(np.median(each)-1),lo99375=ci[2],hi99375=ci[3],primary=int((m,r) in PRIMARY and b=='both' and metric=='decode' and card=='A')))
 for row in tables:
  for base in ['Native3','Segmented3']:
   row['vs_'+base]=100*(row['decode_tok_s']/x[row['card'],row['band'],base,'decode']-1)
 return dict(natural=tables,comparisons=pairs,per_prompt=per,repeats=rep)
def snapshots(ticks,methods,depths):
 refs={(x['band'],x['key'],int(x['anchor']),x['method']):x for x in methods}
 assert len(refs)==246*16
 def aggregate(rows):
  t=defaultdict(list)
  for x in rows:
   ident=x['band'],x['key'],int(x['anchor']),x['method']
   t[ident].append((int(x['rep']),int(x['ns']),int(x['n'])))
  out={}
  for ix,v in t.items():
   assert sorted(x[0] for x in v)==[1,2,3] and len(set(x[2] for x in v))==1
   out[ix]=(st.median(x[1] for x in v),v[0][2])
  return out
 clocks=aggregate(ticks);seg=aggregate(depths)
 assert len(clocks)==3936 and clocks.keys()==refs.keys() and len(seg)==3690
 table=[];control=[];interval=[];diag=[];oracles=[]
 for b in BANDS:
  ix=sorted(k[:3] for k in clocks if k[0]==b and k[3]=='Native3')
  assert len(ix)==(127 if b=='8K' else 119)
  u=np.array([[seg[*k,str(d)] for d in range(1,16)] for k in ix])
  n=u[:,:,1];t=u[:,:,0]*1e-9
  speed=n.sum(0)/t.sum(0);M=len(ix)
  for lo,hi in [(3,3),(1,15),(2,5),(2,3)]:
   ns=n[:,lo-1:hi];ts=t[:,lo-1:hi]
   r=0
   for _ in range(100):
    j=(ns-r*ts).argmax(1)
    ii=np.arange(M)
    z=ns[ii,j].sum()/ts[ii,j].sum()
    if abs(z-r)<1.e-9:break
    r=z
   low,high=0.,float((ns/ts).max()+1)
   for _ in range(75):
    mid=(low+high)/2
    if (ns-ts*mid).max(1).sum()>=0:low=mid
    else:high=mid
   assert abs(z-low)<1e-7
   oracles.append(dict(band=b,range=f'{lo}-{hi}',N=int(ns[ii,j].sum()),T=ts[ii,j].sum(),tok_s=z,vs_segmented3=100*(z/speed[2]-1)))
  def arrays(method):return np.array([clocks[*k,method] for k in ix]).T
  ref={m:arrays(m)[1].sum()*1e9/arrays(m)[0].sum() for m in ARMS[:2]}
  for m in ARMS:
   rows=[refs[*k,m] for k in ix]
   kk=np.array([int(x['k']) for x in rows]);ii=np.arange(M)
   live,N=arrays(m)
   pt,N0=arrays(m if m in ARMS[:2] else 'pre_'+m)
   assert np.array_equal(N,N0) and np.array_equal(n[ii,kk-1],N)
   t0=pt.sum()*1e-9;r=N.sum()*1e9/live.sum();rr=N.sum()/t0
   extra=(live-pt).mean()/1e3
   tab=dict(band=b,method=m,prefixes=M,total_N=N.sum(),total_ns=live.sum(),segmented_pricing_gross=N.sum()/t[ii,kk-1].sum(),
     preset_tok_s=rr,online_tok_s=r,live_ms=live.mean()*1e-6,p95_ms=np.percentile(live,95)*1e-6,
     p99_ms=np.percentile(live,99)*1e-6,vs_native=gain(r,ref['Native3']),vs_segmented=gain(r,ref['Segmented3']),
     preset_vs_native=gain(rr,ref['Native3']),extra_us=extra,avg_k=kk.mean(),mean_N=N.mean())
   table.append(tab)
   for name,rate0 in ref.items():
    control.append(dict(band=b,method=m,baseline=name,extra_us=extra,break_even_us=1e6*(N.sum()/rate0-t0)/M,
       plus1_us=1e6*(N.sum()/(1.01*rate0)-t0)/M))
   interval.append(dict(band=b,method=m,n=M,mean_reads=sumf(rows,'reads')/M,mean_lock=sumf(rows,'m')/M,
     check1=sumf(rows,'b1'),check2=sumf(rows,'b2'),one_read=sum(int(x['reads'])==1 for x in rows),
     early=sumf(rows,'ahead'),p1=100*np.mean(kk==1),p4plus=100*np.mean(kk>=4),p6plus=100*np.mean(kk>=6),p8plus=100*np.mean(kk>=8),
     p15=100*np.mean(kk==15),online_tok_s=r,**{f'k{i}':int((kk==i).sum()) for i in range(1,16)}))
   for field in ('k','m'):
    for j in sorted(set(int(x[field]) for x in rows)):
     mask=np.array([int(x[field])==j for x in rows])
     dt=(live-arrays('Native3')[0])[mask].sum()
     dn=(N-arrays('Native3')[1])[mask].sum()
     diag.append(dict(band=b,method=m,group=field,value=j,n=int(mask.sum()),extra_n=int(dn),extra_ns=int(dt),
       surplus_tokens=dn-dt*ref['Native3']/1e9,control_us=(live-pt)[mask].mean()*1e-3))
 return dict(T3_budget=control,T4=table,T4_oracle=oracles,T5=interval,T5_detail=diag)
def recompute(path):
 a=natural(rd(path/'requests.csv'))
 for k,v in a.items():write(path/({'natural':'T6','comparisons':'T7','per_prompt':'T7_prompt','repeats':'T7_rep'}[k]+'.csv'),v)
 for k,v in snapshots(rd(path/'snapshot_ns.csv'),rd(path/'snapshot_actions.csv'),rd(path/'price_ns.csv')).items():write(path/(k+'.csv'),v)
if __name__=='__main__':recompute(Path(sys.argv[1]))
