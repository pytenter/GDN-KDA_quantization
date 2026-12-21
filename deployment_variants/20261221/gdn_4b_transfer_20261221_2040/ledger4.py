"""Summarize deployment trials without host, user, wall-clock timestamps or private payloads."""
import json, pathlib
P=pathlib.Path
def read(path):return json.loads(P(path).read_bytes())
runs=read('release4/runs.json')
assert read('ALL_DONE.json')['plan']==192
rows=[]
for f in sorted(P('ops').glob('*.log.json')):
 job=f.name.partition('.')[0]; a=read(f)
 assert a['cmd'][3]==job and a['cmd'][:2]==['bash','execute.sh']
 code=a['status']
 if job in runs:
  assert code==0 and P('ops',job+'.done').is_file()
  reason='included'
 elif job.startswith('qual1ar') and code:reason='missing fold file'
 elif job.startswith('qual2spec') and code:reason='read draft KV allocation too early'
 elif job.startswith('qual3spec') and code:reason='nonfinite logits before empty-shard fix'
 elif job.startswith('qual3spec'):reason='superseded by corrected paired qualification'
 else:reason='extra setup trial'
 rows.append(dict(job=job,argv=a['cmd'],duration_s=a['elapsed'],exit_code=code,included=job in runs,result=reason))
assert set(x['job'] for x in rows if x['included'])==set(runs)
P('release4/ledger.json').write_text(json.dumps(rows,indent=2)+'\n')
print('ledger',len(rows),'included',sum(x['included'] for x in rows))
