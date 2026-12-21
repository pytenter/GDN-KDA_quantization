"""Public-only computations. Ratios use pooled counts, paired resampling within strata."""
import json,csv,math,sys
import numpy as np
from pathlib import Path
from collections import Counter,defaultdict
from statistics import median,mean
from itertools import combinations
BANDS=('8K','32K')
S=('C0','C1','C2','C3')
ARM={'A':('Native3','Segmented3',*S),'B':('Native3','Segmented3','C3')}
def rd(path):
 with Path(path).open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
def dump(p,rows):
 rows=list(rows)
 tmp=p.with_suffix('.tmp')
 with tmp.open('w',encoding='utf8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
  w.writeheader();w.writerows(rows)
 tmp.replace(p)
def tot(rows,col):return sum(int(x[col]) for x in rows)
def rate(rows,metric):
 n,t=('decode_n','decode_ns') if metric=='decode' else ('n','total_ns')
 return tot(rows,n)*1e9/tot(rows,t)
def gain(v,r):return (v/r-1)*100
def by_cost(data):
 tab=[]
 for b in BANDS:
  for tag in S:
   group=[r for r in data if r['band']==b and r['method']==tag];M=len(group)
   assert M==(127 if b=='8K' else 119)
   def us(k):return sum(float(x[k]) for x in group)/M
   def time(a):return tot(group,a+'_ns')/1e9
   n=tot(group,'N')
   P=n/time('preset');F=tot(group,'N3')/time('fixed');R=n/time('live')
   tab.append(dict(band=b,method=tag,n=M,total_N=n,total_N3=tot(group,'N3'),fixed3=F,preset=P,live=R,
    gross_pct=gain(P,F),budget_us=1e6*(n/F-time('preset'))/M,extra_us=(time('live')-time('preset'))*1e6/M,
    net_pct=gain(R,F),mean_decisions=us('decisions'),read_us=us('read_us'),feature_us=us('feature_us'),
    predict_us=us('predict_us'),cost_us=us('cost_us'),decision_us=us('decision_us'),switch_us=us('switch_us'),
    same=tot(group,'same'),max_p_err=max(float(r['p_err']) for r in group)))
 return tab
def stats(records):
 sizes=Counter((r['card'],r['method']) for r in records)
 assert len(records)==864 and sizes=={(card,m):96 for card,arms in ARM.items() for m in arms}
 group=defaultdict(list);stratum=defaultdict(set)
 for x in records:
  group[x['card'],x['band'],x['method']].append(x)
  stratum[x['band'],x['entropy'],x['fold']].add(x['key'])
 assert len(stratum)==16 and all(len(t)==2 for t in stratum.values())
 rng=np.random.default_rng(446)
 keys={};samples={}
 for b in BANDS:
  keys[b]=[k for z in sorted(stratum) if z[0]==b for k in sorted(stratum[z])]
  samples[b]=(rng.integers(0,2,size=(10000,8,2))+np.arange(8)[None,:,None]*2).reshape(10000,16)
 tab=[];per=[];bykey={};byboot={};bres=[];pmap={}
 for c,methods in ARM.items():
  for b in BANDS:
   for m in methods:
    g=group[c,b,m];assert len(g)==48
    n=tot(g,'decode_n');w=tot(g,'rounds');a=tot(g,'decisions');k=tot(g,'proposed')
    for r in (1,2,3):
     s=[x for x in g if int(x['rep'])==r];assert len(s)==16
     bres.append(dict(card=c,band=b,method=m,rep=r,decode_tok_s=rate(s,'decode'),e2e_tok_s=rate(s,'e2e'),decode_n=tot(s,'decode_n'),decode_ns=tot(s,'decode_ns'),n=tot(s,'n'),total_ns=tot(s,'total_ns')))
    tab.append(dict(card=c,band=b,method=m,prompts=16,requests=48,decode_tok_s=rate(g,'decode'),e2e_tok_s=rate(g,'e2e'),
      first_s=tot(g,'ttft_ns')/48e9,median_first_s=median(int(x['ttft_ns']) for x in g)*1e-9,rounds=w,
      decode_n=n,total_n=tot(g,'n'),mean_N=n/w,mean_k=k/w,mean_L=tot(g,'L')/w,decisions=a,reads_per_k=a*1000/n,
      reads_per_round=a/w,first_continue_pct=100*tot(g,'continued')/w if a else 'NA',
      peak_MiB=max(int(x['peak']) for x in g)/2**20,reserved_MiB=max(int(x['reserved']) for x in g)/2**20,
      eos=sum(x['stop']=='stop' for x in g),limit=sum(x['stop']=='length' for x in g),
      minimum=min(x['decode_tok_s'] for x in bres[-3:]),maximum=max(x['decode_tok_s'] for x in bres[-3:]),
      **{'k'+str(i):tot(g,'k'+str(i)) for i in range(1,16)}))
    for metric,nt,tt in [('decode','decode_n','decode_ns'),('e2e','n','total_ns')]:
     a=[]
     for key in keys[b]:
      s=[x for x in g if x['key']==key]
      assert sorted(int(x['rep']) for x in s)==[1,2,3]
      a.append((tot(s,nt),tot(s,tt)))
     x=np.asarray(a,np.int64);u=x[samples[b]].sum(1)
     ix=c,b,m,metric
     byboot[ix]=u[:,0]/u[:,1];bykey[ix]=x[:,0]/x[:,1];pmap[ix]=x[:,0].sum()/x[:,1].sum()
 pairs=[]
 for c,mm in ARM.items():
  comparisons=[('C3','Segmented3'),('C3','Native3'),('Segmented3','Native3')]
  if c=='A':comparisons+=[(y,x) for x,y in combinations(S,2)]+[(y,x) for y in S[:-1] for x in mm[:2]]
  for method,base in comparisons:
   for metric in ('decode','e2e'):
    allrat=[];allbs=[];allkey=[]
    for b in BANDS:
     i=(c,b,method,metric);j=(c,b,base,metric)
     point=pmap[i]/pmap[j];boot=byboot[i]/byboot[j];r=bykey[i]/bykey[j]
     allrat.append(point);allbs.append(boot);allkey.append(r)
     for key,x in zip(keys[b],r):per.append(dict(card=c,band=b,key=key,method=method,baseline=base,metric=metric,gain_pct=(x-1)*100))
    for b,point,boot,r in zip([*BANDS,'both'],[*allrat,np.sqrt(allrat[0]*allrat[1])],[*allbs,np.sqrt(allbs[0]*allbs[1])],[*allkey,np.concatenate(allkey)]):
     primary=c=='A' and metric=='decode' and b=='both' and method=='C3' and base in ('Segmented3','Native3')
     alpha=.025 if primary else .05
     ci=np.quantile((boot-1)*100,[alpha/2,1-alpha/2])
     pairs.append(dict(card=c,band=b,method=method,baseline=base,metric=metric,n=len(r),gain_pct=100*(point-1),confidence=100*(1-alpha),
       lower=ci[0],upper=ci[1],wins=int((r>1).sum()),ties=int((r==1).sum()),losses=int((r<1).sum()),prompt_median_pct=100*(np.median(r)-1),primary=int(primary)))
 verdict=[]
 for y in ('Segmented3','Native3'):
  def result(c,b):return next(x for x in pairs if (x['card'],x['band'],x['method'],x['baseline'],x['metric'])==(c,b,'C3',y,'decode'))
  main=result('A','both')
  a,f=[result('A',b)['gain_pct'] for b in BANDS]
  verdict.append(dict(baseline=y,decode8_pct=a,decode32_pct=f,combined_pct=main['gain_pct'],low975=main['lower'],high975=main['upper'],
    B8_pct=result('B','8K')['gain_pct'],B32_pct=result('B','32K')['gain_pct'],B_combined_pct=result('B','both')['gain_pct'],positive=int(min(a,f,main['lower'])>0)))
 return dict(T7=tab,T7_pairs=pairs,T7_repeats=bres,T7_prompts=per,T8=verdict)
def calc(p):
 out=stats(rd(p/'requests.csv'))
 out['T6']=by_cost(rd(p/'cost_pairs.csv'))
 return out
if __name__=='__main__':
 p=Path(sys.argv[1])
 for name,a in calc(p).items():
  b=rd(p/(name+'.csv'))
  assert len(a)==len(b)
  for x,y in zip(a,b):
   for k,h in x.items():
    if isinstance(h,str):assert h==y[k]
    else:assert math.isclose(float(y[k]),h,abs_tol=1e-8)
  print(name,len(b),'OK')
