"""Private stdout -> ar_extra.py only. No prompt, tokens, text or device IDs exported."""
import sys,json,hashlib,array,gzip,csv,pathlib,statistics,collections
from pathlib import Path as P
def rd(p):return json.loads(p.read_bytes())
def sha(a):return hashlib.sha256(array.array('I',a)).hexdigest()
tl=collections.defaultdict(list)
for x in map(json.loads,open('logs/telemetry.jsonl')):
 for s in x['gpu']:
  i,u,used,util,temp,freq,power,cap=s.split(',')
  if float(util)>=80:tl[int(i)].append([float(q)for q in [freq,power,temp,cap]])
print(json.dumps(dict(telemetry={str(i):dict(n=len(x),sm_mhz=statistics.mean(t[0] for t in x),power_W=statistics.mean(t[1]for t in x),max_temp_C=max(t[2] for t in x),limit_W=max(t[3]for t in x))for i,x in tl.items()})))
u=set()
for m in ['9B','4B']:
 for d in sorted(P('deploy',m,'out').glob('02_eval-main_*-AR')):
  assert rd(d/'complete.json')['passed']
  for f in sorted((d/'requests').glob('*.json')):
   r=rd(f);assert sha(r['ids'])==r['output_sha256'] and r['first_tokens']==1
   assert r['job_id']not in u;u.add(r['job_id'])
   assert 'DECODE/1/1'in r['graph_histogram']and not any(t.startswith('DECODE/')and t!='DECODE/1/1' for t in r['graph_histogram'])
   print(json.dumps({k:r[k] for k in ['job_id','history_sha256','input_sha256','output_sha256','decode_tokens','decode_seconds']},separators=(',',':'))[:-1]+',"pack":'+json.dumps([round((y[1]-z[1])*1e6)for y,z in zip(r['packets'][1:],r['packets'])],separators=(',',':'))+'}')
assert len(u)==896
