from launch32 import *
import validation as v
from statistics import median
import json,datetime
def status():
 info=[]
 for i in range(2):
  staged={}
  jobs_i=[(tag,k,m)for tag in ('ar32','test32')for k,m in names(i,tag)]
  first_missing=False
  for tag,k,m in jobs_i:
   p=Path('out')/(tag+str(i))
   f=p/'requests'/f"early:{Q[k]['band']}:{k}:{m}:0.json"
   if not f.exists():
    first_missing=True;continue
   assert not first_missing
   t=rd(f)
   assert t['output_sha256']==v.hh(t['ids']) and t['input_sha256']==Q[k]['input_sha256'] and t['limit']==4096 and t['protocol']==sha(Path('plans')/(tag+str(i)+'.sources'))
   if m!='ar':
    a=staged[k,'ar']
    assert a['ids']==t['ids'] and a['finish']==t['finish'] and sha(p/'rounds'/f.name)==t['rounds_sha256']
   staged[k,m]=t
  stats=dict(device=i,valid=len(staged),paired=sum(1 for k,m in staged if m!='ar'),finished_topics=sum(1 for k,m in staged if m=='ar' and sum(k==u for u,t in staged)==7))
  durations={}
  for s in (True,False):
   for b in ('speed8','speed32'):
    vals=[x for (k,m),x in staged.items() if Q[k]['band']==b and (m=='ar')==s]
    if vals:durations[s,b]=(sum(x['decode_tokens']for x in vals)/sum(x['decode_seconds']for x in vals),sum(x['decode_tokens']for x in vals)/len(vals),sum(x['ttft']for x in vals)/len(vals))
  if len(staged)>=16:
   sec=0
   for tag,k,m in jobs_i[len(staged):]:
    b=Q[k]['band']
    rate,_,tt=durations.get((False,b),(0.,0,durations[True,b][2]))
    if not rate:break
    sec+=tt+staged[k,'ar']['decode_tokens']/rate
   else:stats['est_remaining_minutes']=round(sec/60,1)
  stats['delivered']=sum(x['output_tokens']for x in staged.values())
  stats['exits']=[rd(f)['status']for f in sorted(Path('ops').glob('*32'+str(i)+'.*.log.json'))]
  info.append(stats)
 return dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),cards=info,complete=Path('COMPLETE.json').exists(),attempts=len(list(Path('ops').glob('*32?.*.log'))),divergences=len(list(Path('out').glob('*32?/*.divergence.json'))))
if __name__=='__main__':
 last=None
 while True:
  r=status()
  if r['cards']!=last or r['complete']:
   print(json.dumps(r),flush=True);last=r['cards']
  if r['complete'] or len(sys.argv)>1:break
  time.sleep(25)
