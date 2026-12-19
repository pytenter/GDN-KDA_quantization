"""Serial, fail-closed gate, no duplicate job ids and no hidden retries."""
import itertools,json,csv,time,subprocess,sys,os,hashlib,fcntl
from pathlib import Path
from runner import read,put,rows,h
from queuecheck import valid,lockid
def run(block,mode,args):
 tag=time.strftime('auto-%m%d-%H%M%S-')+block+'-'+mode
 cmd=['bash','src/single.sh',tag,block,mode,*list(map(str,args))]
 print(time.ctime(),cmd,flush=True)
 r=subprocess.run(cmd)
 if r.returncode or not Path('ops/'+tag+'/exit.rc').exists() or Path('ops/'+tag+'/exit.rc').read_text().strip()!='0':raise RuntimeError((tag,r.returncode))
 return tag
def specqual(d,ar):
 f=Path('ops')/d;ref=Path('ops')/ar
 assert (f/'exit.rc').read_text().strip()==(ref/'exit.rc').read_text().strip()=='0'
 g=read(f/'graphs.json');assert len(g['states'])==len(set(g['states'].values()))==15 and len(g['grouped'])==90
 n=0
 for p in ref.glob('p2:*:0:*.json'):
  x=read(p)
  tests=list(f.glob('p2:'+p.name.split(':')[1]+':*:'+('long' if x['cap']==4096 else 'test*')+'.json'))
  assert len(tests)==(1 if x['cap']==4096 else 17)
  for t in tests:
   y=read(t);n+=1
   assert x['ids']==y['ids'] and x['finish']==y['finish'] and x['input_sha']==y['input_sha'],(t,x['n'],y['n'])
   ks=t.name.split(':')[2].split('-')
   for i,z in enumerate(y['trace']['rounds']):
    assert z['fold']==1 and int(ks[i%len(ks)])==z['k'] and z['rows']==z['w']==z['k']+1
 assert n==86
def ended(tag):
 p=Path('ops')/tag
 assert (p/'exit.rc').read_text().strip()=='0'
 return p
def trials(tag,keys,cross=False):
 p=ended(tag)
 plan=read('frozen/micro.json'); data=[]
 for key in keys:
  assert (p/(key+'.valid.json')).is_file()
  doc=read(p/('p2:'+key+':3:micro.json'))
  ref=read(Path('private/reference')/(key+'.json'))
  assert doc['ids']==ref['ids'][:doc['n']]
  for turn in ([0] if cross else plan[key]['turns']):
   z=read(p/(key+'.'+str(turn)+'.micro.json'))
   assert z['done'] and z['plan']==plan[key]
   data.append(z)
   checks=[x for x in z['rows'] if x['kind']=='check' and x['rep']==1]
   assert len(checks)==(60 if cross else 20)
   for y in checks:assert y['residual']['rel_l2']<1e-4
   if not cross:
    from select_route import ratio
    for s in [0,8,16,32]:
     assert ratio(z['rows'],s,'wall')>0 and ratio(z['rows'],s,'extend')>0
 return data
def source(tag):
 f=ended(tag)
 for line in (f/'source.sha').read_text().splitlines():
  digest,path=line.split()
  if Path(path).name in ('worker.py','runner.py','numeric.py','numeric_mla.py','single.sh','extend_route.py','draft_mla.py','execution.py','grouped.py','branches.py','telemetry.py','snapshot.py','queuecheck.py','paired.py','micro.py'):
   assert h(Path(path).read_bytes())==digest,path
 m=read(f/'manifest.json')
 assert m['numeric']=='aligned' and m['gpu']=='NVIDIA GeForce RTX 4090' and m['uuid'].replace('GPU-','')==os.environ['P2_GPU_UUID'].replace('GPU-','')
 a=read(f/'loaded.json'); assert 'bfloat16' in a['dtype']
 deps={n:v['sha256'] for n,v in a['sources'].items() if n.startswith('sglang.')}
 state=read(f/'state.json')
 assert state['buffers']['temporal']['dtype']=='torch.float32'
 spec=m['block']=='B'
 if spec:
  g=read(f/'graphs.json')
  assert state['cache_len']==32 and state['fold_on_commit'] and g['splits']==16 and len(g['grouped'])==90
  proof=read(f/'draft-route.json')
  assert proof['hits'] and all(n>0 for n in proof['hits'].values())
  if m['mode'] in ('formal','qual','fork'):
   assert all(f", {m['splits']}, 'wall')" in name for name in proof['hits'])
 return dict(versions={k:m[k] for k in ('torch','cuda','python','triton','sglang','gpu')},private_gpu=h(m['uuid'].encode()),args=h(json.dumps(m['argv']).encode()),deps=deps)
def launch(block,mode,route,args=()):
 os.environ['P26_ROUTE']=route
 os.environ['P26_SPLITS']=str(read('frozen/winner.json')['new'] if route=='new' else 0)
 return run(block,mode,args)
def certify(mode,tag,route):
 m=source(tag);base=read('frozen/runtime.json')[route]
 assert m['versions']==base['versions'] and m['private_gpu']==base['private_gpu'] and m['args']==base['args']
 assert all(m['deps'].get(n)==v for n,v in base['deps'].items())
def mark(n,value=None):
 p=Path('ops')/(n+'.json')
 if value is not None:put(p,value)
 return read(p) if p.exists() else None
def qualification():
 if Path('frozen/gate.json').exists():
  assert lockid()==read('frozen/gate.json')['signature']
  return
 record=mark('qualifications') or {}
 for route in ['ar','old','new']:
  if route not in record:
   tag=launch('A1' if route=='ar' else 'B','qual',route)
   record[route]=tag;mark('qualifications',record)
  if route!='ar':specqual(record[route],record['ar'])
 stamps={r:source(t) for r,t in record.items()}
 assert stamps['old']==stamps['new']
 if not Path('frozen/runtime.json').exists():put('frozen/runtime.json',stamps)
 assert read('frozen/runtime.json')==stamps
 put('frozen/gate.json',dict(tags=record,signature=lockid(),issued=time.time()))
def runplan(extra=False):
 sig=lockid();assert read('frozen/gate.json')['signature']==sig
 plan=Path(os.getenv('P26_PLAN','frozen/online.csv'))
 jobs=rows(plan);out=Path(os.getenv('P26_DATA','raw'));out.mkdir(exist_ok=True)
 if not extra:assert len(jobs)==512 and h(plan.read_bytes())==read('frozen/protocol.json')['queue_sha']
 i=0
 for (block,route),part in itertools.groupby(jobs,key=lambda r:(r['block'],r['route'])):
  part=list(part);end=i+len(part)
  for j in part:
   d=out/('r'+j['repeat']+'-'+j['key']+'-'+j['arm']+'.json')
   if d.exists() and not d.with_suffix('.sha').exists():
    d.rename('ops/orphan-'+str(time.time_ns())+'-'+d.name)
  if any(not valid(j,sig) for j in part):
   t=launch(block,'formal',route,[i,end]);certify('formal',t,route)
  assert all(valid(j,sig) for j in part)
  i=end;print('SEALED',i,len(jobs),route,flush=True)
 for key,part in itertools.groupby(sorted(jobs,key=lambda r:r['key']),key=lambda r:r['key']):
  docs=[read(out/('r'+j['repeat']+'-'+key+'-'+j['arm']+'.json')) for j in part]
  assert len(docs)==(6 if extra else 16)
  assert all(x['ids']==docs[0]['ids'] and x['finish']==docs[0]['finish'] for x in docs)
 mark('extra-complete' if extra else 'formal-complete',dict(signature=sig,requests=i))
def forks():
 sig=lockid();assert read('ops/formal-complete.json')['signature']==sig
 def pending():
  for r in rows('frozen/panel.csv'):
   proof=[p for p in Path('ops').glob('*/'+r['key']+'.validated.json') if read(p)['signature']==sig]
   if not proof:yield r['key']; continue
   assert len(proof)==1
   p,=proof
   assert all(h((p.parent/n).read_bytes())==v for n,v in read(p)['files'].items())
 missing=list(pending())
 if missing:
  tag=launch('B','fork','new',missing)
  certify('fork',tag,'new')
 assert not list(pending())
 mark('fork-complete',dict(signature=sig,keys=32))
def export():
 import extract,branch_export
 for f in ('online.csv','panel.csv','micro.json','protocol.json','winner.json'):
  p=Path('frozen')/f
  (Path('results')/f).write_bytes(p.read_bytes())
 extract.export(Path('.'))
 branch_export.export(Path('.'))
def extra():
 from explore import decide
 x=decide()
 p=Path('extra');p.mkdir(exist_ok=True)
 if x:
  os.environ.update(P26_PLAN='results/extra_plan.csv',P26_DATA='extra')
  runplan(True)
  docs=[]
  for j in x:
   y=read(p/('r'+str(j['repeat'])+'-'+j['key']+'-'+j['arm']+'.json'))
   docs.append(dict(j,**{k:y[k] for k in ('n','input_sha','output_sha','decode_n','ttft_ns','decode_ns','total_ns')},end=y['finish']['type']))
  from tables import write
  write('extra_natural.csv',docs)
 mark('all-complete',dict(formal=512,extra=len(x),fork=32,ts=time.time(),signature=lockid()))
def main():
 from select_route import freeze
 cross,fit=sys.argv[1:3]
 plan=read('frozen/micro.json')
 trials(cross,['v3-speed32-096','he-speed8-01'],True)
 source(cross);source(fit)
 f=trials(fit,[n for n,x in plan.items() if x['fold']=='0'])
 if not Path('frozen/winner.json').exists():freeze(f)
 winner=read('frozen/winner.json')
 assert all(h((Path('src')/n).read_bytes())==sig for n,sig in winner['sources'].items())
 print('FROZEN',winner['decision'],winner['new'],flush=True)
 keys=[k for k,x in plan.items() if x['fold']!='0']
 tag=mark('holdout')
 if not tag:
  tag=launch('B','micro','mix',keys)
  mark('holdout',tag)
 source(tag)
 trials(tag,keys)
 qualification()
 runplan()
 forks()
 export()
 extra()
if __name__=='__main__':
 os.environ['RESULTS']='results'
 with open('ops/controller.lock','a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  main()
