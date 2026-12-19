"""Publish only execution counts, anonymised telemetry and stable dependency IDs."""
from tables import *
def aggregate(d,proof):
 p=read(proof);q=read(d/'ops/all-complete.json')
 assert p['formal']==q['formal']==512 and p['keys']==q['fork']==32
 assert p['wall']==len(load('all_branches.csv')) and len(load('strict_branches.csv'))==p['eligible']
 assert p['features']==len(load('features.csv'))
 assert q['extra']==len(load('extra_plan.csv'))
 if q['extra']:
  z=load('extra_natural.csv');assert len(z)==q['extra']
  for x in z:
   f=d/'extra'/("r"+x['repeat']+"-"+x['key']+"-"+x['arm']+".json")
   a=read(f);assert sha(f)==read(f.with_suffix('.sha'))['sha'] and a['signature']==q['signature']
   ref=read(d/'raw'/("r1-"+x['key']+"-A1.json"))
   assert a['ids']==ref['ids'] and a['finish']==ref['finish'] and a['input_sha']==ref['input_sha']
   assert all(str(a[k])==x[k] for k in ('input_sha','output_sha','decode_n','n','decode_ns','total_ns'))
 runs=[];fail=[]
 for f in sorted((d/'ops').glob('*/engine.log')):
  x=f.parent;doc=read(x/'manifest.json') if (x/'manifest.json').exists() else {}
  rc=(x/'exit.rc').read_text().strip() if (x/'exit.rc').exists() else 'unknown'
  r=dict(tag=x.name,mode=doc.get('mode'),route=doc.get('route'),block=doc.get('block'),split=doc.get('splits'),exit=rc,source_sha=sha(x/'source.sha') if (x/'source.sha').exists() else None,log_sha=sha(f),captured=sha(x/'draft-route.json') if (x/'draft-route.json').exists() else None)
  runs.append(r)
  if rc!='0':fail.append(r)
 write('runs.csv',runs);jsonfile('failures.json',fail)
 records=[]
 for f in (d/'ops').glob('*.system.jsonl'):
  for line in f.read_text().splitlines():
   a=json.loads(line);sample=a.pop('device','').split(',')
   if len(sample)==6:
    records.append(dict(a,**dict(zip(['used_MiB','free_MiB','util_pct','temperature_C','SM_MHz','power_W'],[float(s) for s in sample]))))
 write('monitor.csv',records)
 jsonfile('private_verification.json',dict(p,extra=q['extra'],signature=q['signature']))
if __name__=='__main__':aggregate(Path(sys.argv[1]),Path(sys.argv[2]))
