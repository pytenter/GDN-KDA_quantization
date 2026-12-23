"""Allowlist log counters. No private lines are copied."""
from pathlib import Path
import re, hashlib, json, sys
from collections import Counter
base=Path(__file__).resolve().parents[1]
def one(f):
 data=f.read_bytes()
 def count(s):return len(re.findall(s,data))
 def nums(s):return sorted(set(map(int,re.findall(s,data))))
 return dict(file=f.name,sha256=hashlib.sha256(data).hexdigest(),completed=count(rb'EARLY_ONLINE '),tracebacks=count(rb'Traceback \(most recent call last\)'),late_compile=count(rb'compile after serving started'),numba_optional=count(rb"No module named 'numba'"),mtp=count(rb'Q4_MTP_MATCHED 15'),split32=nums(rb'P0_SHARD (\d+) False 32'),lm=nums(rb'P0_CAPTURE verify lm (\d+) True'),graph=count(rb'EARLY_SEGMENTS_READY'))
def main():
 status=json.loads((base/'status.json').read_text())
 assert status['state']=='DONE'
 logs=[one(f)for f in sorted((base/'ops').glob('P?-*B-*.log'))]
 pre=base.with_name(base.name.removesuffix('_r2'))
 oldlogs=[one(f)for f in sorted((pre/'ops').glob('P?-*B-qual*.log'))] if pre!=base else []
 for ph in ['P1','P2'] if status['selected']=='TAU40' else ['P1']:
  for m in ('9B','4B'):
   for i in '01':
    for tag in ('qual','formal'):
     items=[r for r in logs if r['file'].startswith(f'{ph}-{m}-{tag}{i}-')]
     assert items and items[-1]['graph'] and items[-1]['mtp'] and not items[-1]['tracebacks']
     assert items[-1]['split32']==items[-1]['lm']==list(range(2,17))
     assert sum(r['completed']for r in items)==(64 if tag=='formal' else (4 if ph=='P1' else 6))
 dest=base/'sanitized'
 (dest/'log_checks.json').write_text(json.dumps(dict(logs=logs,initial_qualification=oldlogs),indent=2))
 print('logs checked',len(logs),sum(x['completed']for x in logs if '-formal' in x['file']))
if __name__=='__main__': main()
