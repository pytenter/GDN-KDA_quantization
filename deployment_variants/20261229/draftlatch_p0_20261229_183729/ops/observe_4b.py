"""Private, read-only gate overlap audit. Does not alter any receipt, input or table."""
import os,time,csv,json,sys,fcntl,collections,io
from pathlib import Path
from datetime import datetime
root=Path(os.environ['RUN'])
ops=Path(os.environ['ops'])
assert root.name=='draftlatch_p0_20261229_183729'
assert json.loads((root/'protocol.json').read_bytes())['routing']=={'9B':0,'4B':1}
dest=ops/(root.name+'.gpu1_observed.csv')
lock=dest.with_suffix('.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
cached={}
def save():
 t0=time.time()-time.perf_counter()
 records=[]
 for s in (root/'share-1.log').read_text().splitlines():
  f=s.split()
  if len(f)<4:continue
  t=datetime.strptime(' '.join(f[:2]),'%Y-%m-%d %H:%M:%S').timestamp()
  records.append((t,f[3]))
 intervals=[(s[0],e[0]) for s,e in zip(records,records[1:]+[(time.time(),'now')]) if s[1]=='external-activity']
 data=[]
 for q in (root/'deploy/4B/out').glob('*/requests/*.json'):
  if q not in cached:
   a=json.loads(q.read_bytes())
   assert a['assignment']['model']=='4B' and a['assignment']['gpu']==1
   cached[q]=(a['job_id'],a['phase'],a['start'],a['end'],q.stat().st_mtime)
  key,phase,x,y,stamp=cached[q]
  beg=x+t0;end=y+t0
  gap=stamp-end
  exact=sum(max(0,min(end,e)-max(beg,s)) for s,e in intervals)
  near=any(s<end+3 and e>beg-3 for s,e in intervals)
  data.append(dict(job=key,phase=phase,seconds='%.3f'%(y-x),gate_seconds_est='%.3f'%exact,observed_overlap=int(exact>0),within_3s=int(near),clock_check_file_delta_s='%.3f'%gap))
 if data:
  tmp=dest.with_suffix('.tmp')
  with tmp.open('w') as f:
   w=csv.DictWriter(f,fieldnames=data[0].keys());w.writeheader()
   for d in sorted(data,key=lambda d:d['job']):w.writerow(d)
  tmp.replace(dest)
  print(time.strftime('%F %T'),len(data),dict(collections.Counter((d['phase'],d['observed_overlap']) for d in data)),flush=True)
while True:
 save()
 if '--watch' not in sys.argv or any((root/f).is_file() for f in ['GPU1_CHECKED.json','GPU1_ERROR.json','DONE.json','FAILED.json']):break
 p=json.loads((root/'START.json').read_bytes())
 if not Path('/proc',str(p['pid'])).exists():break
 time.sleep(60)

