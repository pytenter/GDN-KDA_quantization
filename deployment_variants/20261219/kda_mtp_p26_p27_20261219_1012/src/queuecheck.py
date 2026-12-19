from pathlib import Path
import json,hashlib,csv,os,array
def H(b):return hashlib.sha256(b).hexdigest()
def load(p):return json.loads(p.read_bytes())
def lockid():
 items=[Path('frozen')/n for n in ('online.csv','panel.csv','protocol.json','winner.json','micro.json','runtime.json')]+[Path('results/inputs.csv'),Path('results/assets.json')]+[Path('src')/n for n in ('runner.py','worker.py','grouped.py','execution.py','evidence.py','single.sh','queuecheck.py','branches.py','snapshot.py','telemetry.py','extend_route.py','draft_mla.py','split_plan.py','micro.py','paired.py')]
 items+=sorted(Path('src').glob('numeric*.py'))
 return H(json.dumps([(str(p),H(p.read_bytes())) for p in items]).encode())
def valid(j,s):
 d=Path(os.getenv('P26_DATA','raw'))/('r'+j['repeat']+'-'+j['key']+'-'+j['arm']+'.json')
 if not d.exists() or not d.with_suffix('.sha').exists():return False
 a=load(d);assert load(d.with_suffix('.sha'))['sha']==H(d.read_bytes())
 assert a['signature']==s and j==a['job'] and a['cap']==4096
 meta=next(r for r in csv.DictReader(open('results/inputs.csv')) if r['key']==j['key'])
 assert a['input_sha']==meta['ling_sha256'] and a['input_len']==int(meta['ling_tokens'])
 assert a['output_sha']==H(array.array('I',a['ids']).tobytes())
 assert a['n']==len(a['ids'])==a['first_n']+a['decode_n']<=4096
 assert a['total_ns']==a['ttft_ns']+a['decode_ns']>0
 assert (a['finish']['type']=='stop' and a['ids'][-1]==156895) or (a['finish']['type']=='length' and a['n']==4096)
 assert 156895 not in a['ids'][:-1]
 m=j['method'];t=a['trace']
 if m[0]=='A':assert t['rows']==t['graph']==t['rounds']==a['n']-1
 else:
  total=1;k=int(m[1:])
  split=load(Path('frozen/winner.json'))['new'] if j['route']=='new' else 0
  for v in t['rounds']:
   assert v['ext_split']==split and v['ext_w']==k+1 and v['ext_graph']==f'p26-{split}-wall' and v['interval_ns']>0
   assert v['extend']==1 and v['draft']==int(k>1)
   assert v['before']==total and v['k']==k and v['w']==v['rows']==k+1 and v['fold']==int(m[0]=='B')
   assert 0<v['N']<=v['logical']==v['L']+1<=k+1
   total+=v['N']
   if total<a['n']:assert v['N']==v['logical']
  assert total==a['n']
 return True

def firstdiff(a,b):
 return next((i+1 for i,(x,y) in enumerate(zip(a,b)) if x!=y),min(len(a),len(b))+1 if len(a)!=len(b) else None)
