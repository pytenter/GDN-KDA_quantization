from pathlib import Path
import os,json,time,datetime,sys,subprocess,collections
R=Path(__file__).resolve().parents[1]
def read(p):return json.loads(p.read_bytes())
def show():
 now=time.time();stamp=datetime.datetime.now().astimezone().isoformat()
 mask=os.environ['CUDA_VISIBLE_DEVICES']
 assert mask==os.environ['P01_UUID']==subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
 stats=subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=index,memory.used,utilization.gpu,temperature.gpu,power.draw','--format=csv,noheader,nounits'],text=True).strip()
 s=read(R/'ops/state.json'); counts={};total=0;formal=0;qa=0;ok=0;last=[];updated=0
 for m in ('9B','4B'):
  for t in ('qualAR','qualSD','AR','force','cal','timed'):
   p=R/'deploy'/m/'out'/t
   if not p.is_dir():continue
   files=list((p/'requests').glob('*.json'))
   n=len(files)
   if n:updated=max(updated,max(f.stat().st_mtime for f in files))
   c=R/'checks'/f'{m}_{t}.json';counts[m+'_'+t]=n
   if t.startswith('qual'):qa+=n
   else:
    total+=n;formal+=n if t in ('AR','timed') else 0
    if c.exists():ok+=read(c)['counts']['requests']
   if files and m==s.get('model') and t==s.get('tag'):
    last=[read(f)for f in sorted(files,key=lambda x:x.stat().st_mtime)[-24:]]
 rate=(sum(v['decode_tokens']for v in last)/sum(v['decode_seconds']for v in last)) if last else None
 a=dict(time=stamp,elapsed_min=round((now-read(R/'ops/started.json')['epoch'])/60,1),state=s['phase'],gpu0=stats,counts=counts,total=total,formal=formal,qualification=qa,checked=ok,age_s=int(now-updated) if updated else None,latest_tps=round(rate,3) if rate else None,divergences=len(list(R.glob('deploy/*/out/*/*.divergence.json'))),verified=(R/'DONE.json').exists() and read(R/'DONE.json')['verified'])
 print(json.dumps(a),flush=True)
 return a['state'] in ('DONE','STOP')
if len(sys.argv)>1:
 while not show():time.sleep(120)
else:show()
