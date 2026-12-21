import time,sys,json,os
from pathlib import Path
O=Path('ops')
goal=sys.argv[1] if len(sys.argv)>1 else 'status'
limit=int(sys.argv[2]) if len(sys.argv)>2 else 3600
start=time.monotonic()
last=None
def val(p):return json.loads(p.read_bytes())
while True:
 tags=sorted(O.glob('owner-*.log'))
 items=O/'ledger.jsonl'
 data=[json.loads(x) for x in items.read_text().splitlines() if x] if items.is_file() else []
 phase=tags[-1].stem if tags else 'activate'
 rc=O/(phase+'.rc')
 p=[e for e in data if e['event']=='start' and not (O/(e['cmd'][3]+'.rc')).exists()]
 active=[]
 for g in range(2):
  for task in p:
   if task['g']==g:
    tag=task['cmd'][3]
    path=O/tag/'engine.log'
    if path.exists():
     with path.open('rb') as f:
      f.seek(max(f.seek(0,2)-16384,0))
      lines=[x for x in f.read().decode(errors='ignore').splitlines() if x.startswith(('BEGIN','P2 CAPTURE','TRAIN SEALED','P2 engine','SEALED','P2 READY','Traceback','AssertionError'))]
     active.append((tag.split('-')[0],g,lines[-1][:80] if lines else '-',int(time.time()-path.stat().st_mtime)))
 n=[len(list(Path(d).glob(pat))) for d,pat in [('raw/train','*.json'),('raw/calibration','*.sha'),('raw/formal','*.sha')]]
 event=data[-1]['event'] if data else '-'
 status=rc.read_text().strip() if rc.is_file() else None
 s=dict(t=time.strftime('%H:%M:%S',time.gmtime()),counts=n,owner=phase,stage=event,active=active,rc=status)
 failed=any(x['event']=='failure' and data[-1]['owner']==x['owner'] for x in data)
 passed=goal=='status' or (goal=='train' and Path('results/fit.json').exists()) or (goal=='pre' and Path('frozen/cal_ready.json').exists()) or (goal=='cal' and Path('frozen/selected.json').exists()) or (goal=='gate' and Path('frozen/protocol.json').exists())
 done=passed or failed or status is not None or time.monotonic()-start>limit or any(x[-1]>1200 for x in active)
 if done or last is None or time.monotonic()-last>=290:
  print(json.dumps(s),flush=True);last=time.monotonic()
 if done:break
 time.sleep(20)
