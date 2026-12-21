"""Private-host read-only status and compact durable progress. No private text or IDs."""
from pathlib import Path
import json,time,os
from collections import Counter
def read(p):return json.loads(p.read_text())
def status():
 rows=list(Path('raw/speed').glob('*/*/*.sha'))
 groups=Counter((f.parent.parent.name+'/'+f.parent.name) for f in rows)
 prior=Path('ops/speed2.rc');p=Path('ops/post1.rc')
 return dict(ts=time.time(),sealed=len(rows),groups=groups,planned=960,last=max([f.stat().st_mtime for f in rows] or [0]),speed_rc=int(prior.read_text()) if prior.is_file() and prior.stat().st_size else None,post_rc=int(p.read_text()) if p.is_file() and p.stat().st_size else None,replay_anchors=len(list(Path('incremental/ops').glob('*/*.inc'))),report=Path('results/REPORT.md').exists())
if __name__=='__main__':
 while True:
  d=status();print(json.dumps(d),flush=True)
  path=Path('ops/live_status.tmp');path.write_text(json.dumps(d));path.replace('ops/live_status.json')
  if d['post_rc'] is not None or d['speed_rc'] not in (0,None):break
  time.sleep(180)
