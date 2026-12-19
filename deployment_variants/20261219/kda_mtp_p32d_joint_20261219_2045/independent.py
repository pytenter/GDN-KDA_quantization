"""Check author tables from separate server totals and a second direct resampling implementation."""
import os,sys,math,json,gzip,csv
import numpy as np
from pathlib import Path
from collections import defaultdict,Counter
def run(d):
 def rows(f):
  with open(d/f) as g:return list(csv.DictReader(g))
 def js(f):return json.loads((d/f).read_bytes())
 report={}
 for name in ('replay','32K','8K'):
  if not (d/(name+'_gate.json')).exists():continue
  prefix=name=='replay'
  summary=js(name+'_independent.json')
  t=summary['totals'];n=0
  def eq(x,y):
   nonlocal n
   assert math.isclose(float(x),float(y),abs_tol=1e-8,rel_tol=2e-10),(name,x,y)
   n+=1
  for s in rows('T1_replay.csv' if prefix else 'T2_'+name+'.csv'):
   m=s['method'];z=t[m]
   for f in ['N','ns','rounds']:eq(z[f],s[f])
   eq(1e9*z['N']/z['ns'],s['decode_tps'])
   eq(z['ns']/(z['rounds']*1e6),s['ms'])
   if not prefix:
    eq(1e9*z['all_tokens']/z['total'],s['e2e'])
    eq(z['accepted']/z['rounds'],s['accepted']);eq(z['checks']/z['rounds'],s['calls_round'])
  v=defaultdict(Counter)
  meta={r['key']:r['entropy'] for r in rows(name+'_requests.csv')}
  keys=sorted(meta);assert len(keys)==16
  if prefix:
   proxy=0;extra=0;e=0;costs=Counter()
   with gzip.open(d/'replay_branches.jsonl.gz','rt') as f:
    for line in f:
     s=json.loads(line)
     if s['remaining']<=4:continue
     for i in (0,1,2):
      arms={a['policy']:a for a in s['branches'] if a['kind']=='wall' and a['rep']==i}
      for m,a in arms.items():
       v[m,s['key']].update(N=a['L']+1,ns=a['wall_ns'])
       costs[m]+=a['wall_ns']-arms['P'+str(a['k'])]['wall_ns']
      stop=arms['DF0']['k']==1
      proxy+=arms['P1' if stop else 'OF1']['wall_ns']
      e+=int(stop)
   assert e==21
   for r in rows('T1_replay.csv'):eq(r['overhead_us'],costs[r['method']]/372000)
   l=rows('incremental.csv')[0]
   eq(l['actual_first_us'],(t['Joint']['ns']-proxy)/372000)
   eq(l['allowed_us'],(t['OF1']['ns']-proxy-(t['OF1']['N']-t['Joint']['N'])*t['OF1']['ns']/t['OF1']['N'])/372000)
  else:
   for r in rows(name+'_requests.csv'):
    v[r['method'],r['key']].update(N=int(r['n'])-1,ns=int(r['total_ns'])-int(r['ttft_ns']))
  rng=np.random.default_rng(321219)
  mult={k:None for k in keys}
  for e in ('high','low'):
   kk=[k for k in keys if meta[k]==e];assert len(kk)==8
   mult.update(zip(kk,rng.multinomial(8,[.125]*8,10000).T,strict=True))
  def totals(m,f):return sum(mult[k]*v[m,k][f] for k in keys)
  rates={m:totals(m,'N')/totals(m,'ns') for m in t}
  for row in rows('replay_pairs.csv' if prefix else 'T5_'+name+'.csv'):
   a,b=row['method'],row['control']
   diff=100*(rates[a]/rates[b]-1)
   eq(row['gain'],100*(t[a]['N']*t[b]['ns']/t[a]['ns']/t[b]['N']-1))
   eq(row['wins'],sum(v[a,k]['N']*v[b,k]['ns']>v[b,k]['N']*v[a,k]['ns'] for k in keys))
   for label,tail in [('',.025)]+([('corrected_',.025/3)] if a=='Joint' else []):
    eq(row[label+'low'],np.percentile(diff,100*tail))
    eq(row[label+'high'],np.percentile(diff,100*(1-tail)))
  report[name]=dict(verified=n,requests=summary['requests'],measurements=summary['timings'],distinct_prompts=len(keys))
 if '32K' in report:
  doc=js('32K_gate.json')
  rates={k:t['N']/t['ns'] for k,t in js('32K_independent.json')['totals'].items()}
  ok=all(rates['Joint']>rates[k] for k in ('P2','DF0','OF1'))
  assert doc['activate_8K']==ok
  if not ok:assert not (d/'8K_requests.csv').exists()
 print(report)
 (d/'independent.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':run(Path(sys.argv[1]))
