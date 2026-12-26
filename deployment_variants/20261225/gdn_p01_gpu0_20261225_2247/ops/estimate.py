"""Approximate remaining run time using only this batch's observed throughputs. No timing used in reports."""
from pathlib import Path
import csv,json,os,time,math,statistics as st,collections as cl
R=Path(__file__).resolve().parents[1]
def load(x):return json.loads(x.read_bytes())
q=list(csv.DictReader(open(R/'jobs.csv')))
done={};samples=cl.defaultdict(list);length=cl.defaultdict(list);clock=cl.defaultdict(list)
for v in q:
 m,b,s,u,a=v['model'],v['dataset'],v['stage'],v['unit'],v['method']
 f=R/'deploy'/m/'out'/s/'requests'/f"early:speed{b[:-1]}:{u}:{a}:{v['rep']}.json"
 if f.exists():
  z=load(f);done[v['job_id']]=z
  if s=='AR':length[m,b].append(z['decode_tokens'])
  for lab in [(m,b,s),(m,None,s),(m,b,'time' if s in ('cal','timed') else s)]:
   samples[lab].append((z['decode_tokens'],z['decode_seconds'],z['ttft']))
now=time.time()
def rate(m,b,s):
 for lab in [(m,b,s),(m,b,'time' if s in ('cal','timed') else s),(m,None,s)]:
  vals=samples.get(lab,[])
  if len(vals)>=2 and sum(y[1]for y in vals):
   return sum(y[0] for y in vals)/sum(y[1]for y in vals),st.mean(y[2]for y in vals)
 return 0,0
missing=cl.defaultdict(float);uncalibrated=set()
for v in q:
 if v['job_id'] in done: continue
 m,b,s,u=v['model'],v['dataset'],v['stage'],v['unit']
 ar=done.get(f'{m}_AR_{u}_ar_0')
 n=ar['decode_tokens'] if ar else st.mean(length[m,b] or length['9B',b] or [2048])
 t,tt=rate(m,b,s)
 if not t:
  uncalibrated.add(m+s)
  prev,h=rate('9B',b,s)
  if prev:t=prev;tt=h
  else:t,tt=rate(m,b,'AR')
  if not t:t,tt=rate('9B',b,'AR')
  if not t:continue
 missing[m,s]+=n/t+tt
print('estimated minutes by model and stage',[(a+b,round(n/60))for (a,b),n in missing.items()])
print('not yet observed (substitute own-batch reference only)',sorted(uncalibrated))
print('stage rates, excl. quals',[(m+s,b,round(rate(m,b,s)[0],2))for m,b,s in samples if b and s!='time' and rate(m,b,s)[0]])

