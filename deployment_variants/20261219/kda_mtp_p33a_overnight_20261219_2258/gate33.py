"""Check stage claims independently before any dependent requests are launched."""
from runner import read,rows,put
from pathlib import Path
import ledger as a
import gzip,json,sys
def gate(s,tag):
 if s=='fit':
  assert len(read('frozen/bank.sha'))==96 and len(rows('results/models33.csv'))==144
  assert len(rows('results/anchor_alignment.csv'))==124
  assert len(rows('results/offline.csv'))==51
  assert read('results/coverage.json')['terminal']==16
  return
 d=Path('ops')/tag
 assert (d/'exit.rc').read_text().strip()==(d.with_suffix('.rc')).read_text().strip()=='0'
 assert read(d/'pass.json')['ok'] and (d/'source.sha').read_bytes()==Path('source.sha').read_bytes()
 assert all(read(d/'manifest.json')[v]==read('private/parent/manifest.json')[v] for v in ('gpu','uuid','argv','torch','triton','sglang','cuda','python','loaded','numeric','route','splits','block'))
 src=read(d/'loaded.json')['sources']
 ref=read('private/parent/loaded.json')['sources']
 for key in set(src)&set(ref):
  if key.startswith('sglang.'):assert src[key]['sha256']==ref[key]['sha256'],key
 if s in ('qual','smoke'):return
 if s=='capture':
  for t in a.plan('capture'):assert a.sealed('capture',t['task_id'],True)
 elif s.startswith('replay'):
  block=s.split('_')[1]
  need={r['task_id'] for r in a.plan('replay') if r['block']==block}
  prior=read('results/prior_anchors.json');seen=set();audit=[]
  with gzip.open('results/oof.jsonl.gz','rt') as f:
   oof={(x[0],x[3]):(x[4],x[5]) for line in f if (x:=json.loads(line))[3] in prior}
  for p,r in prior.items():
   name=block+'-'+r['key']+'-'+str(r['pos'])
   assert a.sealed('replay',name,True)
   b=a.load('replay',name);assert b['prefix_sha']==p and b['ok'] and b['strict']
   for x in b['branches']:
    if x['kind']=='wall':
     assert x['task_id'] not in seen
     seen.add(x['task_id'])
    elif x['policy'] not in ('P2','P3'):
     v,k=oof[x['policy'],p]
     err=abs(x['values'][0]-v)
     assert err<5e-5 and k==x['k']-2,(name,x['policy'],err,k,x['k'])
     audit.append(dict(prefix_sha=p,method=x['policy'],cpu=v,gpu=x['values'][0],error=err,go=k))
  assert need==seen and len(seen)==3348 and len(audit)==124*7
  from shared import write
  write('results/check_'+block+'.csv',audit)
 else:
  import independent33 as ind
  g='aa' if s.startswith('aa_') else 'natural'
  jobs=[t for t in a.plan(g) if t['session' if g=='aa' else 'wave']==s.split('_')[-1]]
  assert len(jobs)==128
  for t in jobs:ind.check_request(ind.raw(g,t['task_id']),t)
if __name__=='__main__':gate(*sys.argv[1:])
