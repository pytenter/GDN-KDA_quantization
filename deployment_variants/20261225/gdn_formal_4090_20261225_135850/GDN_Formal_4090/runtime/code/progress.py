from pathlib import Path
import time,sys,csv,json,collections,os,shutil,subprocess
from statistics import mean
from audit import R,rd,rows,write,ih,reqname
def update():
 jobs=rows(R/'jobs.csv')
 state=rd(R/'status.json')['state'] if (R/'status.json').exists() else 'QUALIFY'
 now=time.time()
 entry=dict(time=now,state=state,disk_free_gb=round(shutil.disk_usage(R).free/1e9,2),cards={})
 for i in [0,1]:
  assigned=[x for x in jobs if int(x['gpu'])==i];complete=[];by=collections.defaultdict(list);a1={}
  for j in assigned:
   tag='run'+j['stage']+str(i);key=j['unit']+('-t'+j['turn'] if j['dataset'] in ('MT','GSM','HE') else '')
   p=R/'deploy'/j['model']/'out'/tag/'requests'/reqname(key,j['method'])
   if not p.exists():continue
   d=rd(p);idx=j['model'],key
   if j['method']=='ar':a1[idx]=d['ids']
   assert d['ids']==a1[idx] and d['assignment']==j and ih(d['ids'])==d['output_sha256']
   complete.append((j,d,p.stat().st_mtime))
   by[j['model'],j['dataset'],j['stage']].append(d['seconds'])
  projected=None
  if len(complete)>=12:
   est=0
   for x in assigned[len(complete):]:
    def times(m,st):return by.get((m,x['dataset'],st),[])
    tt=times(x['model'],x['stage']) or times('9B',x['stage']) or times(x['model'],'AR') or times('9B','AR')
    est+=mean(tt) if tt else 0
   if complete:
    since=complete[0][2]-complete[0][1]['seconds']
    engines={(j['model'],j['stage'])for j in assigned[len(complete):]}-{(j['model'],j['stage'])for j,d,t in complete}
    projected=round(est*max(1,(complete[-1][2]-since)/sum(d['seconds'] for _,d,_ in complete))+len(engines)*90)
  tail=complete[-32:]
  entry['cards'][str(i)]=dict(checked_outputs=len(complete),remaining=len(assigned)-len(complete),last=complete[-1][0]['job_id'] if complete else None,eta_seconds=projected,recent_decode_tps=round(sum(y['decode_tokens'] for _,y,_ in tail)/sum(y['decode_seconds'] for _,y,_ in tail),3) if tail and sum(y['decode_seconds'] for _,y,_ in tail) else None,age_seconds=int(now-tail[-1][2]) if tail else None)
 entry['gpu']=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu,power.draw','--format=csv,noheader,nounits'],text=True).splitlines()
 write(R/'ops/progress.json',entry)
 print(json.dumps(entry),flush=True)
 return state
if __name__=='__main__':
 while True:
  if update() in ['DONE','INCOMPLETE'] or '--once' in sys.argv:break
  time.sleep(90)
