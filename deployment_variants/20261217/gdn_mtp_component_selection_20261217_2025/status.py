from pathlib import Path
import os,json,datetime,sys,statistics
from collections import Counter
w=Path(sys.argv[1]);plans=json.loads((w/'tasks.json').read_bytes())
def read(f):return json.loads(f.read_bytes())
print(datetime.datetime.now(datetime.timezone.utc).isoformat(),w.name)
summary=Counter()
for name,t in plans.items():
 j=w/'out'/name
 if not j.exists():continue
 k=t['phase'];m=j/'manifest.json';n=len(read(m)['executions'])if m.exists()else '?'
 rs=sorted((j/'requests').glob('*.json'))
 summary[k]+=len(rs)
 rc=w/(name+'.rc.json');old=w/(name+'.rc')
 ret=read(rc)['code']if rc.exists()else old.read_text().strip() if old.exists()else '-'
 if (j/'checked.json').exists():
  summary['checked-'+k]+=len(rs)
  continue
 p=list(map(read,rs))
 times=[v['seconds']for v in p]
 print(name,len(rs),'/',n,'rc',ret,'cross',len(list((j/'cross').glob('*.json'))),'mean',round(statistics.mean(times),2)if times else '-',flush=True)
print(dict(summary))
