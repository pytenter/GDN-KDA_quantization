"""Recalculate published ratios from independent server totals and a separate resampling implementation."""
import math,csv,json,sys
from pathlib import Path
from collections import defaultdict
import numpy as np
def verify(d):
 def rows(file):
  with open(d/file) as f:return list(csv.DictReader(f))
 def equal(a,b):assert math.isclose(float(a),float(b),abs_tol=1e-7,rel_tol=1e-9),(a,b)
 doc=json.loads((d/'recheck.json').read_text());raw=doc['totals']
 n=0
 for p,file in [('natural','T1_natural.csv'),('closed','T8_online.csv'),('opt','T7_replay.csv')]:
  for row in rows(file):
   tag=p+'_'+('' if p=='opt' else row['band']+'_')+row['method']
   t=raw[tag];a=t['N']*1e9/t['ns']
   equal(a,row['net_tps' if p=='opt' else 'decode_tps']);n+=1
   if p=='opt':
    equal(t['N'],row['triplicate_N']);equal(t['ns']/1e6/t['rounds'],row['ms_round'])
    for m in ('DF0','P2','Native2'):
     b=raw['opt_'+m];rate=b['N']*1e9/b['ns']
     equal((a/rate-1)*100,row['vs_'+m])
     equal((t['N']*1e6/rate-t['ns']/1e3)/t['rounds']+float(row['overhead']),row['budget_'+m])
   else:
    equal(t['rounds'],row['rounds']);equal(t['N'],row['decode_tokens'])
 for row in rows('T3_forced.csv'):
  tag='probe_'+row['policy']+'_'+row['arm']+'_'+row['k']
  equal(raw[tag]['ns']/raw[tag]['rounds']/1000,row['wall_us']);n+=1
 # Independent aggregation in integer nanoseconds, resample actual prompt vectors.
 for p,file in [('natural','T1_natural.csv'),('closed','T8_online.csv'),('opt','T7_replay.csv')]:
  data=rows('replay_wall.csv' if p=='opt' else p+'_requests.csv')
  for item in rows(file):
   b=item.get('band','32K')
   groups=defaultdict(lambda:[0,0]);e={}
   for row in data:
    if row.get('band',b)!=b:continue
    ident=row['key'],row['method'];e[row['key']]=row['entropy']
    groups[ident][0]+=int(row['N' if p=='opt' else 'decode_n'])
    groups[ident][1]+=int(row['ns' if p=='opt' else 'decode_ns'])
   rng=np.random.default_rng(20261219)
   a=np.zeros((10000,4),dtype=np.int64);base='Native2' if p=='natural' else 'P2'
   for q in ('high','low'):
    ids=sorted([k for k,v in e.items() if v==q]);assert len(ids)==8
    mat=np.asarray([groups[k,item['method']]+groups[k,base] for k in ids])
    a+=rng.multinomial(8,[.125]*8,10000)@mat
   ratios=100*((a[:,0]/a[:,1])/(a[:,2]/a[:,3])-1)
   field='vs_P2' if p=='opt' else 'gain'
   for v,s in zip(np.percentile(ratios,[2.5,97.5]),['_low','_high']):equal(v,item[field+s]);n+=1
 print('Independent totals & intervals OK',n)
 (d/'independent.json').write_text(json.dumps(dict(checks=n,requests=doc['counts'],paired_bootstrap_verified=True,raw_totals_verified=True),indent=2)+'\n')
if __name__=='__main__':verify(Path(sys.argv[1]))
