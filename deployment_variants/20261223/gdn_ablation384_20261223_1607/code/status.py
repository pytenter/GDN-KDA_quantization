from pathlib import Path
import csv,json,datetime,time,collections,statistics
root=Path(__file__).resolve().parents[1]
def read(p):return json.loads(p.read_bytes())
jobs=list(csv.DictReader(open(root/'plan/jobs_384.csv',encoding='utf-8-sig')))
refs={(m,x['key']):int(x['output_tokens']) for m,rr in read(root/'plan/refs.json').items()for x in rr}
print(datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'))
rs={};rates={}
for m in ('9B','4B'):
 w=root/m
 for i in '01':
  for f in (w/'out'/('formal'+i)/'requests').glob('*.json'):
   x=read(f);assert x['run_id']==root.name and x['job_id'] not in rs
   rs[x['job_id']]=x
 def rate(l):return sum(x['decode_tokens']for x in l)/sum(x['decode_seconds']for x in l)
 for context in ('8K','32K'):
  a=[x for x in jobs if x['model']==m and x['context']==context]
  kk=sorted(set(x['key'] for x in a if x['job_id'] in rs)-set(x['key'] for x in a if x['job_id']not in rs))
  if kk:
   print(m,context,'fully paired',len(kk),{n:round(rate([rs[x['job_id']]for x in a if x['key']in kk and x['arm']==n]),3)for n in sorted(set(x['arm'] for x in a))})
for i in '01':
 row=[x for x in jobs if x['gpu']==i];left=0;details=[]
 for m in ('9B','4B'):
  g=[x for x in row if x['model']==m]
  done=[rs[x['job_id']]for x in g if x['job_id'] in rs]
  missing=[x for x in g if x['job_id']not in rs]
  rate0=rate(done) if done else None
  details.append([m,len(done),round(rate0,2)if rate0 else '-'])
  if missing:
   for x in missing:
    z=[rs[j['job_id']] for j in g if j['job_id'] in rs and x['context']==j['context'] and x['arm']==j['arm']]
    d=[rs[j['job_id']] for j in g if j['job_id'] in rs and x['context']==j['context']]
    r=rate(z) if len(z)>1 else rate(d) if d else rate0 or (110 if m=='9B' else 180)
    left+=(refs[m,x['key']]-1)/r+(.7 if x['context']=='8K'else 3.1)*(1 if m=='9B'else .65)+.10
   if not done:left+=100
 print('GPU',i,details,'estimated min',round(left/60,1))
print('receipts',len(rs),'of',len(jobs))
