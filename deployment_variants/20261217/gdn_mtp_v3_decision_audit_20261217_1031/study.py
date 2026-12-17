"""Offline job validation / OOF choice. Only reads receipts on the same card as each arm."""
from common import *
cfg=read(W/'config.json')
arms=cfg['pilot_main'];assert len(arms)==35
REFS=cfg['mr_refs']
EARLY=(8,64,256,1024);ALL=(*EARLY,1536,2048,3072,3840)
EOS=(248044,248046)
def controlhash():return sha(W/'frozen.sha256')
def receipt(f,protocol):
 x=read(f);assert x['protocol']==protocol
 assert digest(x['ids'])==x['output_sha256'] and len(x['ids'])==x['output_tokens'] and x['first_tokens']==1
 assert x['input_sha256']==FOLDS[x['key']]['input_sha256'] and x['input_tokens']==FOLDS[x['key']]['length']
 assert x['finish']['type'] in ('stop','length') and not set(x['ids'][:-1]).intersection(EOS)
 assert x['decode_tokens']==len(x['ids'])-1 and abs(x['seconds']-x['ttft']-x['decode_seconds'])<1e-6
 assert sha(rounds(f))==x['rounds_sha256']
 rr=read(rounds(f));b=1
 for r in rr:
  assert r['before']==b and r['graph'] and r['wall_ns']>0 and 1<=r['k']<=15 and r['verify_width']==r['k']+1
  assert r['before']<r['after']<=b+r['k']+1
  assert sum(r['bursts'])==r['k']-1 and len(r['decisions'])==len(r['actions'])
  b=r['after']
 assert b==len(x['ids']) and len(rr)==x['rounds']
 return x,rr
def compare_ext(rows):
 d={r['method']:r for r in rows};s=d[S]['k']
 for key,k in [(PLUS,min(15,s+1)),(MIN2,max(s,2)),(MIN3,max(s,3))]:
  assert d[key]['k']==k and d[key]['decisions']==d[S]['decisions'],(key,s,d[key]['k'])
 for m in FX:
  assert not d[m]['actions'] and d[m]['k']==int(m[5:])
 for m in E+[PLUS,MIN2,MIN3]:
  assert d[m]['decisions']==list(range(1,len(d[m]['actions'])+1)) and d[m]['decisions'] and d[m]['decisions'][-1]<=14
def block(z,phase,protocol):
 assert z['finished'] and z['protocol']==protocol and z['config']==arms
 rows=z['rows'];phase_counts={'highref':70,'cost':120,'smoke':38}
 if phase in phase_counts:assert len(rows)==phase_counts[phase]
 for x in rows:
  assert x['graph'] and 1<=x['n']==len(x['output'])<=x['verify_width']==x['k']+1==len(x['cand']) and x['wall_ns']>0
  assert x['cand'][1:x['n']]==x['output'][:-1]
 if phase=='highref':
  for i in [0,1]:
   q=[r for r in rows if r['repeat']==i];assert len(q)==35 and {r['method'] for r in q}==set(arms)
   compare_ext(q)
  for (m,),v in by(rows,'method').items():
   a,b=v
   for j in 'cand output ring k actions decisions n'.split():assert a[j]==b[j],(m,j)
 if phase=='smoke':
  assert all(r.get('repeat_equal')for r in rows[:35])
  compare_ext(rows[:35]);assert all(x['rollback_equal'] for x in rows[35:])
  assert [x['n'] for x in rows[35:]]==[1,3,6]
 if phase=='cost':
  assert all(r['equal'] for r in rows),[(r['variant'],r['method'])for r in rows if not r['equal']][:3]
 if phase=='div':assert rows[1]['repeat_equal']
def audit(job,task,protocol):
 phase=task['phase'];dev=task['device'];g=task['band'];r=task['rep']
 m=read(job/'manifest.json');a=read(job/'complete.json');b=read(job/'physical.json');gr=read(job/'graphs.json')
 assert m['schedule']==job.name and m['protocol']==protocol and m['gpu']=='NVIDIA GeForce RTX 4090'
 assert m['code_sha256']==sha(W/'src/online3.py') and m['controller']==sha(W/'config.json')
 assert m['kmax']==15 and m['seed']==1 and m['natural_stop'] and m['ring']==b['ring_length']==32 and b['state_kv_dtype']=='torch.bfloat16'
 assert b['buffers']['temporal']['dtype']=='torch.float32' and b['buffers']['temporal']['shape'][0]==24
 assert m['sglang']=='0.5.19' and m['torch'].startswith('2.9.1') and m['cuda']=='12.8' and m['triton']=='3.5.1'
 assert m['model']==read(W/'new-test.json')['archived_manifest']['model']
 arg=m['argv']
 for flag,expected in [('--context-length','40750'),('--max-total-tokens','40782'),('--chunked-prefill-size','4096'),('--max-running-requests','1'),('--dtype','bfloat16'),('--stream-interval','1')]:
  assert arg[arg.index(flag)+1]==expected
 rt=read(job/'target-path.json')
 assert gr['target_widths']==gr['draft_extend_widths']==list(range(2,17))
 assert gr['real_and_graph_batch']==1 and gr['target_split_count']==gr['draft_extend_split_count']==rt['split_count']==32 and rt['partial_dtype']=='torch.float32'
 assert read(job/'action-parity.json')['passed'] and a['passed']
 if phase=='qualify':
  assert read(job/'eager-graph.json')['pass_all'] and read(job/'native-vs-segmented.json')['passed']
  assert len(read(job/'native-vs-segmented.json')['compared'])==15
 plan={'highref':ALL,'smoke':(8,32,64),'cost':(64,1024)}
 expected=[];ns=0;diff=[];did_flush=False
 keys=task['keys']
 assert len(keys)==len(set(keys))
 source=read(W/'input-tokens.json')
 for key in keys:
  names={'qualify':arms+['force'+str(j)for j in range(1,16)],'cost':[C],'div':[A,S]}.get(phase,REFS)
  if phase=='hi':names=set(task['actual'][key].values())
  for meth in names:
   f=request(job,key,meth,r);expected.append(f)
   x,rr=receipt(f,protocol)
   assert x['method']==meth and x['key']==key and x['repeat']==r
   limit={'qualify':64,'smoke':96}.get(phase,4096)
   assert len(x['ids'])<=limit and (x['finish']['type']!='length' or len(x['ids'])==limit)
   if phase=='qualify':did_flush|=any(bool(v['ring_before'][2]) for v in rr)
   if phase=='qualify' and meth in REFS:
    old=read(W/'regression.json')[key+':'+meth]
    assert old['short']==x['output_sha256'] and old['len']==len(x['ids']),(key,meth,'baseline output')
   if phase=='hi' and not r and meth in REFS:
    orig=read(request(dest(g,'highref',dev),key,meth))
    if any(orig[b]!=x[b] for b in ('output_sha256','output_tokens','finish')):diff.append((key,meth))
   if phase=='div':
    orig=read(request(dest(g,'hi',dev),key,meth));assert x['ids']==orig['ids']
   if phase not in plan and phase!='div':continue
   last=set();data=source[key]['input_ids']
   mark=plan.get(phase,())
   if phase=='div':mark=[read(W/'old.json')[key+':'+meth]['before']]
   for p in mark:
    z=next((y for y in rr if y['before']>=p),None)
    if z is None or z['before'] in last or z['before']>4080:continue
    pos=z['before'];last.add(pos);u=read(job/'cross'/f'{g}-{key}-{meth}-{pos}.json')
    assert u['generated']==pos and u['source']==meth and u['device']==dev and u['key']==key and u['epoch']==job.name
    assert u['prefix']==digest(data+x['ids'][:pos]) and u['position']==len(data)+pos-1 and u['state'] and u['seed_hash']
    assert p in u['plan'] or phase=='div'
    block(u,phase,protocol);ns+=1;did_flush|=bool(u['ring0'][2])
    if phase in ('highref','smoke'):
     br=next(t for t in u['rows'] if t['method']==meth)
     assert br['output'][:z['after']-pos]==x['ids'][pos:z['after']] and z['k']==br['k'] and br['actions']==z['actions']
 assert set(expected)==set((job/'requests').glob('*.json')) and len(expected)==a['requests']
 assert ns==len(list((job/'cross').glob('*.json')))
 assert not diff,('intervention',diff)
 if phase in ('highref','smoke','cost'):assert ns>0
 if phase=='qualify':assert did_flush,('no flush sampled',job.name)
 return dict(phase=phase,band=g,device=dev,requests=len(expected),starts=ns,flush=did_flush,peak=read(job/'memory.json')['peak_mib'],rep=r,protocol=protocol)
def select(g):
 units=collections.defaultdict(list);allstarts=[]
 for d in [0,1]:
  job=dest(g,'highref',d)
  for f in sorted((job/'cross').glob('*.json')):
   z=read(f);p=z['plan'][0];k=z['key']
   if p not in EARLY:continue
   for x in z['rows']:
    if x['method'] not in [A]+FX+E:continue
    n=next((j for j,t in enumerate(x['output'],1) if t in EOS),x['n'])
    units[k,p,x['method']].append((n,x['wall_ns']/1e9,x['k']))
 def mean(seq):
  assert seq
  return tuple(statistics.mean(c) for c in zip(*seq))
 table={};valid={}
 for k in ks(g):
  valid[k]=[p for p in EARLY if len(units[k,p,A])==6]
  for m in [A]+FX+E:
   if valid[k]:table[k,m]=mean([mean(units[k,p,m]) for p in valid[k]])
 picks={};details=[]
 for fold in range(4):
  train=[k for k in ks(g) if FOLDS[k]['fold']!=fold];test=sorted(set(ks(g))-set(train));assert len(train)==24 and len(test)==8
  def score(m,group=train):
   n,t,k=mean([table[x,m]for x in group if valid[x]])
   return (n/t,k)
  target=score(A)[1]
  for c,grid in [('fast',E),('match',E),('dev',FX)]:
   v={m:score(m)for m in grid}
   pick=min(grid,key=lambda m:(abs(v[m][1]-target),grid.index(m)) if c=='match' else (-v[m][0],v[m][1],grid.index(m)))
   for m,(rate,kbar) in v.items():
    details.append(dict(group=g,fold=fold,rule=c,arm=m,selected=m==pick,threshold=cfg['bounds'][g].get(m),tps=rate,k=kbar,A=target,gap=kbar-target,endpoint=m in [grid[0],grid[-1]],train=label('|'.join(train)),test=label('|'.join(test)),train_prompts=sum(bool(valid[t])for t in train),test_prompts=sum(bool(valid[t])for t in test),test_k=score(m,test)[1] if m==pick else None,test_A=score(A,test)[1]))
   for key in test:picks.setdefault(key,{}).update({c:pick})
 for key,v in picks.items():
  for rule in cfg['natural']:v.setdefault(rule,rule)
 write(R/f'{g}_chosen.json',picks);save(g+'_selection',details);return picks
def divergence(g):
 old={};candidates=collections.defaultdict(list)
 for k in ks(g):
  d=FOLDS[k]['device'];job=dest(g,'hi',d)
  a,b=[read(request(job,k,m)) for m in [A,S]]
  j=first(a['ids'],b['ids'])
  if not j or j<=1:continue
  meta={}
  for x in (a,b):
   seq=read(rounds(request(job,k,x['method'])))
   z=next(r for r in seq if r['before']<j<=r['after'])
   if z['before']>4080:break
   meta[x['method']]=dict(before=z['before'],k=z['k'],ref=x['ids'][z['before']:j],div=j)
  if len(meta)!=2:continue
  for m,n in [(A,S),(S,A)]:meta[m]['peer']=meta[n]['k']
  capped=any(x['finish']['type']=='length' for x in (a,b))
  candidates[capped].append((k,meta))
 for cap,data in candidates.items():
  for k,meta in sorted(data,key=lambda pair:label(pair[0]))[:2]:
   for m in [A,S]:old[k+':'+m]=meta[m]
 return old
