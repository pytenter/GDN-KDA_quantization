"""Independent reconstruction on the frozen fixed-three trajectories."""
from src.shared import rows,stream,read,write
from src.joint_check import evaluate
from pathlib import Path
import sys
def audit(a,d):
 bank=read(d/'short.json')
 meta={r['key']:r for r in rows(d/'inputs.csv')}
 expected={r['prefix_sha']:r for r in rows(d/'prior_actions.csv')}
 records=[]
 for r in stream(a/'trajectory.jsonl.gz'):
  p=r['prefix_sha']
  if p not in expected:continue
  x=expected.pop(p)
  assert x['key']==r['key'] and int(x['pos'])==r['pos']
  f,t=evaluate(bank,r['key'],meta,1,[r['p1']])
  g=u=''
  if f<=t:k=1
  else:
   g,u=evaluate(bank,r['key'],meta,2,[r['p1'],r['p2']]);k=2+int(g>u)
  assert k==int(x['joint'])
  records.append(dict(key=x['key'],pos=x['pos'],prefix_sha=p,q2=t,f01=f,q3=u,f12=g,chosen=k))
 assert not expected and len(records)==124
 write(d/'trajectory_rebuild.csv',records)
if __name__=='__main__':audit(*map(Path,sys.argv[1:]))
