from check_raw import *
import numpy as np
from collections import Counter,defaultdict
from statistics import geometric_mean as gm
BASE=['M1','STATIC','TAU40','NOLOCK','C500']
MODELS={'9B':BASE,'4B':BASE+['M2','V3']}
CORE=[('M1','STATIC'),('M1','TAU40'),('C500','NOLOCK'),('M1','C500')]
def pairs(m):return CORE+([('M1','V3'),('M2','M1')] if m=='4B'else [])
def summarize(pr,ev,freq):
 t=[];depth=[];fidelity=[];bycell=[];changes=[]
 keys=['rounds','proposed','accepted','delivered','decisions','wait_ns','switch_ns','sched_ns','clip','raw_first','raw_all','decode_n','decode_sec','full_n','full_sec','verify','empty','ttft']
 for model,arms in MODELS.items():
  for g in ('8K','32K','all'):
   z=[x for x in pr if x['model']==model and g in (x['context'],'all')]
   for arm in arms:
    sub=[x for x in z if x['arm']==arm]
    for i in ('0','1','all'):
     r=[x for x in sub if i in ('all',x['gpu'])]
     a={n:sum(x[n]for x in r)for n in keys};nj=len(r)
     rounds=a['rounds'];tok=a['decode_n'];sec=a['decode_sec'];d=a['decisions']
     c=dict(model=model,context=g,arm=arm,gpu=i,n=nj,tps=tok/sec,e2e=a['full_n']/a['full_sec'],ttft_s=a['ttft']/nj,
      mean_k=a['proposed']/rounds,mean_l=a['accepted']/rounds,mean_n=tok/rounds,ms=1e3*sec/rounds,reads_per_round=d/rounds,
      extra_reads=d-rounds,reads_per_1k=d*1000/tok,extra_per_1k=(d-rounds)*1000/tok,verify_per_1k=a['verify']*1000/tok,
      wait_ms_per_round=a['wait_ns']/rounds/1e6,wait_us_per_read=a['wait_ns']/d/1e3,switch_us_per_round=a['switch_ns']/rounds/1e3,
      sched_ms=a['sched_ns']/rounds/1e6,stop=sum(x['stop']=='stop'for x in r),limit=sum(x['stop']=='length'for x in r),**a)
     if i!='all':
      if g!='all':bycell.append(c)
      continue
     t.append(c)
     hist=sum((freq[model,x['key'],arm]for x in r),Counter())
     for k in range(1,16):depth.append(dict(model=model,context=g,arm=arm,k=k,count=hist[k],fraction=hist[k]/rounds))
    if arm=='STATIC':assert len(hist)==1 or g=='all'
   for a,b in pairs(model):
    stats=Counter()
    for x in z:
     if x['arm']!=a:continue
     key=x['key'];aa=ev[model,key,a];bb=ev[model,key,b]
     matches=set(aa)&set(bb);sc=Counter(matched=0,k_diff=0,action_diff=0,submit_diff=0,read_diff=0)
     for u in matches:
      ka,ma,la,na=aa[u];kb,mb,lb,nb=bb[u]
      sc.update(matched=1,k_diff=int(ka!=kb),action_diff=int(ma!=mb),submit_diff=int(na!=nb),read_diff=int(len(ma)!=len(mb)))
     stats.update(sc);stats.update(different_keys=int(sc['action_diff']>0),keys=1)
     if g!='all':changes.append(dict(model=model,key=key,gpu=x['gpu'],context=g,first=a,second=b,**sc))
    fidelity.append(dict(model=model,context=g,first=a,second=b,**stats))
 save(TABLES/'throughput.csv',t);save(TABLES/'per_card.csv',bycell);save(TABLES/'depth.csv',depth);save(TABLES/'actions_matched.csv',fidelity);save(TABLES/'actions_by_prompt.csv',changes)
 return t
def independent(pr,verify=True):
 # Independent implementation. Totals derived from packet timing and round boundaries.
 subjects={x['key']:(x['gpu'],x['context'],x['entropy'])for x in pr}
 strata=defaultdict(list)
 for id in sorted(subjects):strata[subjects[id]].append(id)
 assert len(strata)==8 and all(len(l)==4 for l in strata.values())
 rng=np.random.Generator(np.random.PCG64(446))
 weights={}
 for s in sorted(strata):weights[s]=np.vstack([np.ones(4),rng.multinomial(4,[.25]*4,size=10000)])
 out=[];di=[];allrows={(x['model'],x['arm'],x['key']):x for x in pr}
 for model,arms in MODELS.items():
  totals=defaultdict(dict)
  for arm in arms:
   for st,ids in strata.items():
    mat=np.array([[allrows[model,arm,k][j] for j in ['decode_n','decode_sec','full_n','full_sec','rounds']]for k in ids])
    cell=st[:2]; totals[arm][cell]=totals[arm].get(cell,0)+weights[st].dot(mat)
  for g in ['all','8K','32K']:
   cells=sorted(c for c in totals['M1']if g in ('all',c[1]))
   ids=[k for k,s in subjects.items()if s[:2]in cells]
   for a,b in pairs(model):
    for metric,col in [('decode',0),('e2e',2)]:
     ratio=np.ones(10001);quantity=np.ones(10001);cost=np.ones(10001)
     for c in cells:
      p,q=totals[a][c],totals[b][c]
      ratio*=p[:,col]*q[:,col+1]/(p[:,col+1]*q[:,col])
      quantity*=p[:,col]*q[:,4]/(q[:,col]*p[:,4])
      cost*=p[:,col+1]*q[:,4]/(q[:,col+1]*p[:,4])
     ratio=ratio**(1/len(cells));quantity=quantity**(1/len(cells));cost=cost**(1/len(cells))
     assert np.max(abs(quantity/cost-ratio))<2e-12
     wins=ties=losses=0
     for k in ids:
      f='decode_sec'if col==0 else 'full_sec'
      d=allrows[model,b,k][f]-allrows[model,a,k][f]
      wins+=d>0;losses+=d<0;ties+=d==0
     v=100*(ratio-1)
     ci=np.percentile(v[1:],[2.5,97.5,.3125,99.6875])
     row=dict(model=model,scope=g,metric=metric,numerator=a,denominator=b,n=len(ids),gain_pct=v[0],lo95=ci[0],hi95=ci[1],wins=wins,ties=ties,losses=losses)
     if g=='all' and col==0 and (a,b)in CORE:row.update(lo_bonf8=ci[2],hi_bonf8=ci[3])
     else:row.update(lo_bonf8='',hi_bonf8='')
     if col==0:di.append(dict(model=model,scope=g,numerator=a,denominator=b,delivery_pct=100*(quantity[0]-1),round_cost_pct=100*(cost[0]-1),gain_pct=v[0],equation_error=abs(quantity[0]/cost[0]-ratio[0])))
     for arm,label in [(a,'tps_num'),(b,'tps_den')]:
      agg=np.stack([totals[arm][c][0] for c in cells]).sum(axis=0)
      row[label]=agg[col]/agg[col+1]
     out.append(row)
 assert len(out)==60
 save(TABLES/'effects_independent.csv',out); save(TABLES/'decomposition.csv',di)
 if verify:
  def key(r):return tuple(r[n]for n in ['model','scope','metric','numerator','denominator'])
  cross={key(q):q for q in load(ROOT/'check_effects.csv')}
  assert len(cross)==len(out)
  err=0.
  for r in out:
   for k,v in r.items():
    a=cross[key(r)][k]
    if isinstance(v,str):assert v==a
    else:assert_equal(v,float(a));err=max(err,abs(v-float(a)))
  print('Independent recomputation PASS |',len(out),'paired results | max abs delta',err)
  (TABLES/'consistency.json').write_text(json.dumps(dict(comparisons=len(out),max_abs_delta=err,bootstrap=10000,seed=446,subjects=len(subjects),max_identity_error=max(z['equation_error']for z in di)),indent=2))
def diagnostics():
 rows=list(load(DATA/'qualification.csv'));out=[]
 for m,arms in MODELS.items():
  for a in arms:
   for card in ['0','1']:
    r=[q for q in rows if q['model']==m and q['method']==a and q['gpu']==card]
    n=sum(int(q['n_reads']) for q in r)
    out.append(dict(model=m,arm=a,gpu=card,n_reads=n,rounds=len(r),**{z+'_us_per_decision':sum(float(q[z+'_us'])for q in r)/n for z in ['feature','predict']}))
 save(TABLES/'probe_events.csv',out)
if __name__=='__main__':
 pr,ev,fr=replay();summarize(pr,ev,fr);independent(pr);diagnostics()
