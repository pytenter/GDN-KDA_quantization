"""Read-only progress from completed atomic requests. No prompts or raw output printed."""
import json, os, csv,hashlib,array,time,datetime
from pathlib import Path
from collections import defaultdict
R=Path(__file__).resolve().parents[1]
def get(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def ids(s):return hashlib.sha256(array.array('I',s)).hexdigest()
def progress():
 hist=list(csv.DictReader(open(R/'repo/results/gdn_ablation384_20261223_1607/receipts_384.csv')))
 cache={(r['model'],r['key']):float(r['seconds'])for r in hist if r['arm']=='M1'}
 lines=[x.split()for x in (R/'ops/timeline').read_text().splitlines()]
 report={'time':int(time.time()),'status':get(R/'status.json')if (R/'status.json').is_file()else {}}
 for ph in ['P1','P2']:
  if not (R/ph).exists():continue
  phase=report[ph]={}
  for i in range(2):
   active=None;eta=0;checked=0;stats={};ratio=[];began=[];errors=[]
   for mo in ('9B','4B'):
    w=R/'deploy'/ph/mo
    tag='formal'+str(i)
    out=w/'out'/tag
    plan=get(w/'plans'/(tag+'.json'))[tag]
    items=sorted(plan['meta'].values(),key=lambda j:int(j['card_sequence']))
    mp=get(w/'methods.json')
    seen=[];pairs={};during=0;remaining=0
    t=[int(x[0])for x in lines if len(x)>4 and x[1:5]==['start',ph,tag,mo]]
    if t:began.append(t[0])
    for j in items:
     k=j['key'];name=mp[j['arm']];ref=get(w/'ref'/str(i)/(k+'.json'))
     f=out/'requests'/('early:'+ref['group']+':'+k+':'+name+':'+j['repeat']+'.json')
     if not f.exists():remaining+=cache[mo,k];continue
     x=get(f)
     if (x['assignment']!=j or x['job_id']!=j['job_id'] or x['ids']!=ref['ids'] or x['finish']!=ref['finish'] or
       x['output_sha256']!=ids(x['ids']) or x['rounds_sha256']!=sha(out/'rounds'/f.name) or x['input_sha256']!=j['input_sha256']):
      errors.append(j['job_id']);continue
     checked+=1;seen.append(x);during+=cache[mo,k]
     pairs.setdefault(k,{})[j['slot']]=x
    est=sum(x['seconds']for x in seen)/during if during else 1.
    if remaining:
     if not t:eta+=145
     elif not seen:eta+=max(0,145-time.time()+t[-1])
     eta+=remaining*est
    full=[x for x in pairs.values() if len(x)==4]
    metrics={}
    for arm,name in mp.items():
     v=[x for d in full for x in d.values() if x['method']==name]
     if v:metrics[arm]=round(sum(x['decode_tokens']for x in v)/sum(x['decode_seconds']for x in v),3)
    stats[mo]=[len(seen),len(full),metrics]
   phase[str(i)]={'verified':checked,'matched_by_model':stats,'minutes_estimate':round(eta/60,1),'errors':errors}
 return report
if __name__=='__main__':print(json.dumps(progress()))
