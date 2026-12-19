"""Private server gate. Trigger on measured point estimates only."""
from shared import *
def gate(dest,job):
 assert Path('ops/'+job+'.rc').read_text().strip()=='0'
 assert read('ops/'+job+'/pass.json')=={'ok':True,'n':16}
 paths=list(Path('raw').glob('opt-*.sha'));assert len(paths)==16
 seen=set();s={m:[0,0,0] for m in ['OF1','OF2','P2']}
 for path in paths:
  ok=read(path);stem=path.stem
  assert sha(path.with_suffix('.json'))==ok['sha']
  for pos,digest in ok['receipts'].items():
   p=Path('ops')/ok['dir']/(stem+'-'+pos+'.json')
   assert sha(p)==digest
   z=read(p);assert z['ok']
   if not z['strict']:continue
   assert z['remaining']>4
   for r in z['branches']:
    if r['kind']!='wall' or r['policy'] not in s:continue
    m=r['policy'];triple=z['prefix_sha'],r['rep'],m
    assert triple not in seen;seen.add(triple)
    s[m][0]+=r['N'];s[m][1]+=r['wall_ns'];s[m][2]+=1
 assert len(seen)==1116 and all(v[2]==372 for v in s.values())
 eligible=[k for k in ['OF1','OF2'] if s[k][0]*s['P2'][1]>s['P2'][0]*s[k][1]]
 summary=dict(metrics=s,eligible=eligible,decision='strictly positive actual throughput vs P2, no CI gate',op=job)
 for name,doc in [('eligible',eligible),('decision',summary)]:
  path=dest/(name+'.json')
  if path.exists():assert read(path)==doc
  else:put(path,doc)
 print(summary)
if __name__=='__main__':
 import sys
 gate(Path('frozen'),sys.argv[1])
