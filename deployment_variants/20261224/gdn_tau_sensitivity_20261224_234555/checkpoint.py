"""Read-only observation, no request material emitted. Stop observing on first suspicious signal."""
import os,json,time,datetime,shutil,sys,subprocess
from pathlib import Path
r=Path(os.environ['RUN'])
def read(p):
 try:return json.loads(p.read_bytes())
 except (OSError,ValueError):return {}
def state():
 v=read(r/'status.json');return (v.get('phase',''),v.get('state',''))
def summarise():
 phase,st=state()
 d=r/(r.name+'_'+phase)
 now=datetime.datetime.now(datetime.timezone.utc)
 print(now.strftime('%H:%M:%S UTC'),phase,st,'free MiB',shutil.disk_usage(r).free//2**20)
 for sc in ['short','speed']:
  p=r/(r.name+'_'+sc)
  if not (p/'deploy/9B').exists(): continue
  print(sc,'quals',len(list(p.glob('deploy/*/out/qual*/complete.json'))),'passed',(p/'checks/qualification.json').exists(),'verified',(p/'COMPLETED.json').exists())
  for i in range(2):
   count=0;last=''
   for m in ['9B','4B']:
    for group in ['AR','SD']:
     tag=p/'deploy'/m/'out'/('run'+group+str(i))
     if not tag.exists():continue
     n=sum(f.suffix=='.json' for f in (tag/'requests').glob('*.json'));count+=n
     last=m+'-'+group+' '+str(n)
   a=read(p/'ops/progress.json').get('cards',{}).get(str(i),{})
   if last:print('GPU',i,'n',count,last,'latest checked',a.get('checked_outputs'),'ETA stage sec',a.get('eta_seconds'),'recent',a.get('recent_decode_tps'))
 diag=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu,temperature.gpu','--format=csv,noheader,nounits'],text=True)
 print('gpu, MiB, %, C',diag.strip().replace('\n',' / '))
def wait(limit):
 end=time.monotonic()+limit
 start=state()
 while time.monotonic()<end:
  if start!=state() or start[1] in ['INCOMPLETE','COMPLETE'] or shutil.disk_usage(r).free<500*1024**2:break
  d=r/(r.name+'_'+start[0])
  if list(d.glob('deploy/*/out/*/*.divergence.json')):print('divergence alarm');break
  for i in '01':
   p=d/('ops/worker'+i+'.jsonl')
   if not p.exists():continue
   items=p.read_text().splitlines()
   if items and json.loads(items[-1]).get('rc',0)!=0:print('failed',i);return
  if start[-1]=='RUNNING':
   prog=read(d/'ops/progress.json')
   if prog and max([0]+[x.get('age_seconds') or 0 for x in prog['cards'].values() if x.get('remaining',0)>0]) > 420:print('stale?');return
  if not subprocess.run(['flock','-n',str(r/'master.lock'),'true']).returncode:break
  time.sleep(min(20,max(0,end-time.monotonic())))
if __name__=='__main__':
 wait(float(sys.argv[1]));summarise()
