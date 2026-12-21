"""Restrict archived 9B counters to the 16 named questions. No model input is read."""
from pathlib import Path
import csv,sys,gzip,json
p=Path(sys.argv[1])
Q=json.load(open('data/questions.json'))
table={}
for r in csv.DictReader(open(p/'tables/cases.csv',encoding='utf-8-sig')):
 k,m=r['key'],r['method']
 if k not in Q or m not in ('fixed15','linear11'):continue
 assert r['input_sha256']==Q[k]['input_sha256']
 table[k,m,int(r['device']),int(r['repeat'])]=r
res=[]
for line in gzip.open(p/'public/formal/kln.jsonl.gz','rt'):
 k,m,d,t,steps=json.loads(line)
 if (k,m,d,t) not in table:continue
 r=table[k,m,d,t]
 assert len(steps)==int(r['rounds']) and sum(y[1] for y in steps)==int(r['accepted'])
 cap=512 if Q[k]['panel']=='screen' else 1024
 elapsed=1;count=0
 for row in steps:
  if elapsed+row[2]>cap:break
  elapsed+=row[2];count+=1
 res.append(dict(key=k,method=m,gpu=d,cap=cap,complete_steps=steps[:count]))
assert len(res)==64
json.dump(res,open('data/9b_rounds.json','w'),separators=(',',':'))
