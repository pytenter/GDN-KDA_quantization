import json,sys,os
from pathlib import Path
def read(p):return json.loads(p.read_bytes()) if p.is_file() else {}
r=Path(sys.argv[1] if len(sys.argv)>1 else os.environ['RUN']).resolve()
if not r.is_dir():raise SystemExit('RUN missing')
print('Campaign',r.name,read(r/'status.json'))
total=0
for s,n in [('short',6912),('speed',1152)]:
 d=r/s
 print(s,read(d/'status.json').get('state','waiting'))
 for g in '01':
  done=sum(1 for _ in (d/'deploy').glob('*/out/run??'+g+'/requests/*.json'))
  total+=done
  p=read(d/'ops/progress.json').get('cards',{}).get(g,{})
  print('GPU',g,done,'/',n//2,'phase receipts; last ETA (s)',p.get('eta_seconds'))
print('receipts',total,'/ 8064','DONE',read(r/'DONE.json').get('verified',False))
