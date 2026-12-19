"""Predeclared F2 gate. Never lower a decision threshold to manufacture a gain."""
from shared import *
import sys
from collections import defaultdict
def gate(d):
 starts={x['prefix_sha']:x for x in stream(d/'scan_branches.jsonl.gz')}
 sessions=list(stream(d/'branch_branches.jsonl.gz'))
 assert len(starts)==len(sessions)==254
 sums=defaultdict(list)
 for x in sessions:
  z=starts[x['prefix_sha']]
  if not z['nested'] or z['remaining']<=4:continue
  two=[v for v in z['branches'] if v['kind']=='wall' and v['k']==2]
  assert len(two)==3
  for tag in ('DF2','EF2'):
   live=[v for v in x['branches'] if v.get('policy')==tag and v['kind']=='live']
   preset=[v for v in x['branches'] if v.get('policy')==tag and v['kind']=='preset']
   act=[v for v in z['branches'] if v['kind']=='wall' and v['k']==live[0]['k']]
   assert len(live)==len(preset)==len(act)==3
   for i,t in enumerate(two):
    assert act[i]['N']==live[i]['N']==preset[i]['N']
    sums[x['band'],tag].append((x['fold'],t['N'],t['wall_ns'],act[i]['N'],act[i]['wall_ns']+live[i]['wall_ns']-preset[i]['wall_ns']))
 evident=[]
 for (b,a),r in sorted(sums.items()):
  def gain(a):
   f,n,t,n1,t1=map(sum,zip(*a))
   return 100*(n1*t/(n*t1)-1)
  by=[gain([v for v in r if v[0]==f]) for f in range(4)]
  evident.append(dict(band=b,policy=a,gain=gain(r),folds=by,passed=gain(r)>0 and sum(i>0 for i in by)>=3))
 both=[b for b in ('8K','32K') if sum(x['passed'] and x['band']==b for x in evident)==2]
 return dict(eligible=both,independent=evident)
if __name__=='__main__':
 d=Path(sys.argv[1]);o=gate(d)
 print('combination gate',o)
 put(d/'combination_gate.json',o);put(Path('frozen/eligible.json'),o['eligible'])
