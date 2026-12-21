"""Aggregate two-question entropy strata and prompt wins. Raw records stay on the server."""
import csv,json,os,math,statistics,itertools
from pathlib import Path
def rd(f):
 with open(f) as h:return list(csv.DictReader(h))
base=Path(os.environ['BASE'])
pan={t['key']:t for t in rd(Path(os.environ['QC'])/'panel.csv')}
for phase in ('screen','confirm'):
 p=base.with_name(base.name+'_'+phase)/'public'
 z=rd(p/'requests.csv')
 assert len(z)==(352 if phase=='screen' else 48)
 names=sorted(set(r['method'] for r in z));base0='Native3'
 out=base/'sanitized'/phase
 out.mkdir(exist_ok=True,parents=True)
 def group(k,m):
  a=sorted((r for r in z if r['key']==k and r['method']==m),key=lambda x:x['rep'])
  assert len(a)==(1 if phase=='screen' else 2)
  assert all(r['card']==pan[k]['card'] and r['band']==pan[k]['band'] for r in a)
  return a
 def speed(v,field):
  weights=[int(r['decode_n'] if field=='decode_ns' else r['n']) for r in v]
  return sum(weights)*1.e9/sum(int(r[field]) for r in v)
 def delta(x):return 100*(x-1)
 def geo(v):return delta(statistics.geometric_mean(v))
 sheets=[]
 for m in names:
  keys=sorted(k for k,r in pan.items() if r['phase']==phase)
  assert len(keys)==8
  for metric in ['decode_ns','total_ns']:
   deltas={}
   for k in keys:
    a=group(k,m);b=group(k,base0)
    assert all(x['input_sha']==y['input_sha'] and x['n']==y['n'] and x['output_sha']==y['output_sha'] and x['rep']==y['rep'] for x,y in zip(a,b))
    deltas[k]=speed(a,metric)/speed(b,metric)
   summary=dict(method=m,metric=metric[:-3],prompt_wins=sum(x>1 for x in deltas.values()),prompt_ties=sum(x==1 for x in deltas.values()),prompt_total=len(keys),prompt_median_pct=delta(statistics.median(deltas.values())))
   for b in ('8K','32K'):
    for ent in ('high','low'):
     v=[deltas[k] for k in keys if pan[k]['band']==b and pan[k]['entropy']==ent]
     assert len(v)==2
     summary[b+'_'+ent+'_pct']=geo(v)
   for rep in (1,2) if phase=='confirm' else (1,):
    ratios=[]
    for b,c in itertools.product(('8K','32K'),'AB'):
     def one(name):return speed([r for r in z if r['method']==name and r['card']==c and r['band']==b and int(r['rep'])==rep],metric)
     ratios.append(one(m)/one(base0))
    summary['rep'+str(rep)+'_pct']=geo(ratios)
   sheets.append(summary)
 with (out/'strata.csv').open('w') as h:
  w=csv.DictWriter(h,fieldnames=list(sheets[0]));w.writeheader();w.writerows(sheets)
 print(phase,len(sheets))
