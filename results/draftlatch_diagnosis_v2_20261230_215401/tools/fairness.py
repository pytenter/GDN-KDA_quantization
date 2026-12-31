"""Break-even budget, not a timing forecast. Preserve measured per-shard token counts and topology."""
import csv,collections,sys,math,statistics
from pathlib import Path as P
src,dst=map(P,sys.argv[1:3])
I=([r for r in csv.DictReader((src/'requests.csv').open()) if r['arm']in ('single104','svip-tuned')and 'main' in r['role'].split('+')] if (src/'requests.csv').exists() else list(csv.DictReader((src/'budget_totals.csv').open())))
def read(n):return list(csv.DictReader((dst/n).open()))
def write(n,x):
 with (dst/n).open('w',newline='')as h:
  w=csv.DictWriter(h,list(x[0]));w.writeheader();w.writerows(x)
def macro(q):
 return math.exp(sum((.125 if d in ('MT','GSM','HE')else .0625)*math.log(r) for (d,g),r in q.items()))
t=[];shards=[];prior=list(csv.DictReader(((dst if (dst/'decomposition.csv').exists() else src)/'decomposition.csv').open()))
for m in ('9B','4B'):
 base=next(r for r in prior if r['model']==m and r['start']=='SH' and r['end']=='DL'and r['ref']=='SVIP')
 target=1+float(base['old_gain'])/100
 pairs={}
 for d in ['GSM','HE','MT','8K','32K']:
  for g in '01':
   z={}
   for arm in ('single104','svip-tuned'):
    rows=[r for r in I if (r['model'],r['gpu'],r['dataset'],r['arm'])==(m,g,d,arm)]
    s=lambda k:sum(float(r[k])for r in rows)
    shards.append(dict(model=m,dataset=d,gpu=g,arm=arm,**{name:s(name)for name in ('decode_tokens','decode_seconds','proposed','rounds','calls','verifies')}))
    z[arm]={'n':s('decode_tokens'),'T':s('decode_seconds')*1000,'continuation':s('proposed')-s('rounds'),'read':s('calls'),'round':s('rounds'),'verify':s('verifies')}
   a,b=z.values();assert a['n']==b['n']>0
   pairs[d,g]=a,b
 for k,share in [('round',False),('read',False),('read',True),('continuation',True),('verify',True)]:
  def ratio(discount):
   return macro({i:(b['T']-share*discount*b[k])/(a['T']-discount*a[k])for i,(a,b)in pairs.items()})
  assert abs(ratio(0)-(1+float(base['new_gain'])/100))<1e-8
  limit=min(v['T']/v[k] for z in pairs.values()for v in (z if share else z[:1]))*.98
  # Search for the first attainable root. Use only values within the positive-time domain.
  previous=0;answer=None
  for j in range(1,1001):
   cur=limit*j/1000
   if ratio(cur)>=target:
    lo=previous;hi=cur
    for _ in range(65):
     mid=(lo+hi)/2
     if ratio(mid)>=target:hi=mid
     else:lo=mid
    answer=hi;break
   previous=cur
  t.append(dict(model=m,unit=k,applies='both'if share else 'A_only',baseline_pct=100*(ratio(0)-1),effect_of_10us_pp=100*(ratio(.010)-ratio(0)),min_us_linear_what_if=answer*1000 if answer is not None else '',reference_pct=100*(target-1)))
write('equal_savings.csv',t)
write('budget_totals.csv',shards)
