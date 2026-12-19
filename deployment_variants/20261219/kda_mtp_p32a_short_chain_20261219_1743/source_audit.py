"""Bind public code to live manifests, validate stage completions and the combination gate."""
from shared import *
from check_gate import gate
import sys
def verify(d,here):
 audit=read(d/'verification.json')
 assert audit['compared_raw_against_A1'] and audit['original_argv_equal']
 assert audit['phases']['scan']==audit['phases']['branch']==32
 assert audit['validated_requests']==32*len(audit['phases'])
 n=0;count=0
 for kind in audit['phases']:
  rc={r['job'] for r in rows(d/(kind+'_requests.csv'))}
  env=read(d/(kind+'_environment.json'))
  assert {x['tag'] for x in env}==rc
  for x in env:
   assert x['device']==audit['device_sha256'] and x['gpu']=='NVIDIA GeForce RTX 4090'
   assert x['sglang']=='0.5.19' and x['exit']=='0'
   assert x['route']=='new' and x['numeric']=='aligned' and x['splits']==16
   assert len(x['graphs']['states'])==15 and x['state']['cache_len']==32
   assert x['state']['buffers']['temporal']['dtype']=='torch.float32'
   assert x['state']['fold_on_commit']
   f=d/(x['tag']+'.sha')
   assert sha(f)==x['source']
   for row in f.read_text().splitlines():
    digest,name=row.split('  ')
    p=here/name
    if name=='src/decision.py':p=here/'adapt/decision.py'
    if name=='src/shared.py':p=here/'shared.py'
    assert sha(p)==digest,name
    n+=1
  for z in stream(d/(kind+'_branches.jsonl.gz')):
   if kind=='scan':
    check=next(v for v in z['branches'] if v['kind']=='check' and v['preset']==3)
    assert check['max_err']<5e-5
   if kind=='branch':
    tests=[q for q in z['branches'] if q['kind']=='qualification']
    assert len(tests)==14 and all(q['cpu_error']<5e-5 for q in tests if q['policy']!='OLD')
    count+=len(tests)-1
 assert gate(d)==read(d/'combination_gate.json')
 assert bool(gate(d)['eligible'])==('both' in audit['phases'])
 print('PASS',n,'source checks,',count,'online probabilities, hardware, phases, combination gate')
if __name__=='__main__':verify(Path(sys.argv[1]),Path(__file__).parent)
