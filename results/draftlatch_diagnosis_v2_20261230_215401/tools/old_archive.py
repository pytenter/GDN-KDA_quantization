"""Private read-only. Set ORR to the Shanghai formal *run* and PC to the P0-C *run*."""
from pathlib import Path as P
import os,json,hashlib,array,csv,collections,statistics
sh,pc=[P(os.environ[k])for k in ['ORR','PC']]
def read(p):return json.loads(p.read_bytes())
def idx(p):return {r['job_id']:r for r in csv.DictReader(p.open()) if r['method']=='ar'}
def key(r):return tuple(r[k]for k in ('model','dataset','unit','turn'))
def ih(ids):return hashlib.sha256(array.array('I',ids)).hexdigest()
def load(p,ix,acc):
 j=read(p/'manifest.json');assert j['p0']['fix']=='aligned2'and j['ring']==32 and j['methods']==['ar']
 assert read(p/'complete.json')['passed']
 for f in (p/'requests').glob('*.json'):
  raw=f.read_bytes();r=json.loads(raw);v=ix[r['job_id']];q=key(v)
  assert q not in acc and v['raw_sha']==hashlib.sha256(raw).hexdigest() and r['first_tokens']==1
  assert ih(r['ids'])==r['output_sha256']==v['output_sha256'] and v['input_sha256']==r['input_sha256']
  assert all(not k.startswith('DECODE/') or k=='DECODE/1/1' for k in r['graph_histogram'])
  assert 'DECODE/1/1'in r['graph_histogram']
  acc[q]=(r['input_sha256'],r['history_sha256'],r['ids'],r['finish'])
a={};b={};power=[]
for stage in ['short','speed']:
 for gpu in [0,1]:
  ix=idx(sh/stage/f'gpu{gpu}.csv')
  for m in ['9B','4B']:load(sh/stage/'deploy'/m/'out'/('runAR'+str(gpu)),ix,a)
  bins=collections.defaultdict(list)
  for r in map(json.loads,(sh/stage/'ops/progress.jsonl').open()):
   for rec in r.get('gpu',[]):
    if not isinstance(rec,str)or len(rec.split(','))!=4:continue
    dev,used,util,p=map(float,rec.split(','))
    if dev==gpu and util>=80:bins['active'].append(p)
  v=bins['active']
  if v:power.append(dict(stage=stage,card=gpu,n=len(v),mean_W=statistics.mean(v),min_W=min(v),max_W=max(v)))
for m in ['9B','4B']:
 for phase in ['short','long']:load(pc/'deploy'/m/'out'/(phase+m+'0A'),idx(pc/'P0_local_results/requests.csv'),b)
assert len(a)==len(b)==896 and a.keys()==b.keys()
stats=[]
for m in ['9B','4B']:
 for d in ['MT','GSM','HE','8K','32K']:
  keys=[q for q in a if q[:2]==(m,d)]
  stats.append(dict(model=m,dataset=d,n=len(keys),exact=sum(a[k]==b[k] for k in keys),**{name:sum(a[k][i]==b[k][i]for k in keys)for i,name in enumerate(['input','history','ids','finish'])}))
print(json.dumps(dict(rows=stats,power=power,ar_decode_graph=True,SH_compact=read(sh/'identity.json')['compact'],PC_compact=read(pc/'protocol.json')['compact'])))
