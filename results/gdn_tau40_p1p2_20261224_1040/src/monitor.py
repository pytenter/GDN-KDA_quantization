"""Five-minute private hardware and queue samples. Never inspects prompts or tokens."""
import time, os,sys,json,csv,subprocess,shutil,collections,statistics,datetime
from pathlib import Path
root=Path(os.environ['RUNROOT'])
read=lambda p:json.loads(p.read_bytes())
def stamp(t):return datetime.datetime.fromtimestamp(t,datetime.timezone(datetime.timedelta(hours=8))).isoformat(timespec='seconds')
def monitor():
 now=time.time()
 step=(root/'status').read_text().strip() if (root/'status').exists() else 'START'
 data=dict(bjt=stamp(now),step=step,free_GiB=round(shutil.disk_usage(root).free/2**30,3),cards={})
 data['hardware']=subprocess.check_output(['nvidia-smi','--query-gpu=index,utilization.gpu,memory.used,memory.free,power.draw,temperature.gpu','--format=csv,noheader,nounits'],text=True).strip().splitlines()
 for phase in ['P1','P2']:
  d=root/(root.name+'_'+phase)
  if not (d/'jobs.csv').is_file():continue
  ph=dict(state=read(d/'status.json')['state'] if (d/'status.json').exists() else 'prepared',cards={})
  data[phase]=ph
  jobs=list(csv.DictReader((d/'jobs.csv').open()))
  for i in [0,1]:
   checked={};tally=collections.Counter();faults=0
   prog=d/'ops/progress.json'
   if prog.exists():checked=read(prog)['cards'][str(i)]
   worker=d/'ops'/f'worker{i}.jsonl'
   if worker.exists():
    faults=sum(bool(json.loads(x).get('rc',0)) for x in worker.read_text().splitlines())
   nn=checked.get('checked_outputs',0)
   for row in [r for r in jobs if int(r["gpu"])==i][:nn]:tally[row['model']+'-'+row['stage']]+=1
   eta=checked.get('eta_seconds')
   ph['cards'][str(i)]=dict(checked=nn,by_engine=tally,remaining=len(jobs)//2-nn,recent_decode_tps=checked.get('recent_decode_tps'),phase_eta_bjt=stamp(now+eta) if eta else None,eta_s=eta,worker_failures=faults,age=checked.get('age_seconds'))
  if (d/'audit_raw.json').exists():ph['audited']=read(d/'audit_raw.json')['physical']
 p=root/'heartbeat.json'
 p.with_suffix('.tmp').write_text(json.dumps(data,indent=2));p.with_suffix('.tmp').replace(p)
 print(json.dumps(data),flush=True)
while True:
 try:monitor()
 except Exception as exc:print(json.dumps(dict(bjt=stamp(time.time()),error=repr(exc))),flush=True)
 if '--once' in sys.argv: break
 time.sleep(295)
