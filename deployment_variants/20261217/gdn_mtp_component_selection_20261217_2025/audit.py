"""CPU receipt verification. No access to unseen data or to any decision-time label."""
from pathlib import Path
import array,os,json,hashlib,math,collections,sys
def read(f):return json.loads(f.read_bytes())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def ids(a):return hashlib.sha256(array.array('I',a)).hexdigest()
def atomic(f,x):
 p=f.with_suffix('.tmp'+str(os.getpid()));p.write_text(json.dumps(x,ensure_ascii=False,allow_nan=False)+'\n')
 with p.open('rb')as h:os.fsync(h.fileno())
 os.replace(p,f)
def update(old,l,k,alpha):
 g,r=old;s=l/k if r is None else .5*(r+l/k)
 return .9*g+.1*(g+(.01 if s<=alpha else -.01)),s
def block(z,phase,methods,h):
 assert z['finished'] and z['protocol']==h and z['config']==methods
 rows=z['rows']
 assert len(rows)==dict(highref=2*len(methods),smoke=len(methods)+3,cost=(len(methods)-1)*20)[phase]
 for x in rows:
  assert x['graph'] and 1<=x['n']==len(x['output'])<=x['verify_width']==x['k']+1==len(x['cand']) and x['wall_ns']>0
  assert x['cand'][1:x['n']]==x['output'][:-1]
  assert len(x['decisions'])==len(x['actions'])
  if x['method']=='specpp':assert x['k']>=2 and (x['variant']=='plain' or min(x['decisions'])==2)
 if phase=='cost':
  for x in rows:
   assert x['equal'],(x['method'],x['variant'],z['key'],z['generated'])
   assert x['events']==(x['repeat']==3)
  assert len({(x['method'],x['variant'],x['repeat'])for x in rows})==len(rows)
  return
 if phase=='smoke':
  assert all(x['repeat_equal']for x in rows[:-3]) and all(x['rollback_equal']for x in rows[-3:])
  assert [x['n']for x in rows[-3:]]==[1,3,6]
 a=None
 for i in range(2 if phase=='highref' else 1):
  q={v['method']:v for v in rows if v['repeat']==i}if phase=='highref' else {v['method']:v for v in rows[:-3]}
  assert set(q)==set(methods)
  assert q['svip-plus']['k']==min(15,q['svip-tuned']['k']+1) and q['svip-plus']['decisions']==q['svip-tuned']['decisions']
  for name in ['lean','linear']:
   u=q[name];m=u['decisions'][-1]
   for b in ('10','01','11'):
    v=q[name+b];assert u['decisions']==v['decisions']
    assert v['k']==u['k']+int(m==u['k'] and b[int(m>1)]=='1'),(name,b,m)
  if a:
   for k in q:
    for col in ('cand','output','ring','k','actions','decisions','n'):assert a[k][col]==q[k][col]
  a=q
def audit(w,name):
 task=read(w/'tasks.json')[name];phase=task['phase'];d=task['device'];g=task['band'];rep=task['rep']
 job=w/'out'/name;m=read(job/'manifest.json');complete=read(job/'complete.json');s=read(job/'physical.json')
 h=sha(w/'frozen.sha256');cfg=read(w/'config.json');methods=cfg['methods'][g];ext=cfg.get('paper')
 assert m['schedule']==name and m['protocol']==h and m['gpu']=='NVIDIA GeForce RTX 4090'
 assert m['code_sha256']==sha(w/'src/online3.py') and m['controller']==sha(w/'config.json')
 assert m['kmax']==15 and m['seed']==1 and m['natural_stop'] and m['ring']==s['ring_length']==32 and s['state_kv_dtype']=='torch.bfloat16'
 assert s['buffers']['temporal']['dtype']=='torch.float32' and s['buffers']['temporal']['shape'][0]==24
 assert m['sglang']=='0.5.19' and m['torch'].startswith('2.9.1') and m['cuda']=='12.8' and m['triton']=='3.5.1'
 assert m['model']==read(w/'new-test.json')['archived_manifest']['model']
 arg=m['argv']
 for flag,v in [('--context-length','40750'),('--max-total-tokens','40782'),('--chunked-prefill-size','4096'),('--max-running-requests','1'),('--dtype','bfloat16'),('--stream-interval','1'),('--mamba-ssm-dtype','float32')]:assert arg[arg.index(flag)+1]==v
 assert '--disable-radix-cache'in arg and complete['passed']
 if phase!='ar':
  gr=read(job/'graphs.json');rt=read(job/'target-path.json')
  assert gr['target_widths']==gr['draft_extend_widths']==list(range(2,17))
  assert gr['real_and_graph_batch']==1 and gr['target_split_count']==gr['draft_extend_split_count']==rt['split_count']==32 and rt['partial_dtype']=='torch.float32'
  assert read(job/'action-parity.json')['passed'] and 'NEXTN' in arg
 else:assert 'NEXTN'not in arg
 if phase=='qualify':
  assert read(job/'eager-graph.json')['pass_all'] and read(job/'native-vs-segmented.json')['passed']
  assert len(read(job/'native-vs-segmented.json')['compared'])==15 and read(job/'switches.json')['exhaustive']==480
 plan={'highref':(8,64,256,1024,1536,2048,3072,3840),'smoke':(8,32,64),'cost':(64,1024)}
 files=[];ns=0;flush=0;diff=[];nround=0
 source=read(w/'input-tokens.json');folds=read(w/'folds.json')
 for key in task['keys']:
  names={'qualify':list(dict.fromkeys(methods+['force'+str(j)for j in range(1,16)]+['fixed'+str(j)for j in range(1,16)])),'cost':['v3'],'hi':methods,'ar':['ar']}.get(phase,cfg['mr_refs'])
  if phase=='hi':assert [i[1]for i in m['executions']if i[0]==key]==task['order'][key]
  if phase in ('hi','ar'):assert d==folds[key]['device']^rep
  for meth in names:
   f=job/'requests'/f'early:{g}:{key}:{meth}:{rep}.json';files.append(f);x=read(f)
   assert x['method']==meth and x['repeat']==rep and x['key']==key and x['protocol']==h
   assert ids(x['ids'])==x['output_sha256'] and len(x['ids'])==x['output_tokens'] and x['first_tokens']==1
   assert x['input_sha256']==folds[key]['input_sha256']==ids(source[key]['input_ids']) and x['input_tokens']==folds[key]['length']
   assert x['finish']['type'] in ('stop','length') and not set(x['ids'][:-1]).intersection({248044,248046})
   assert x['decode_tokens']==len(x['ids'])-1 and abs(x['seconds']-x['ttft']-x['decode_seconds'])<1e-6
   limit={'qualify':64,'smoke':96}.get(phase,4096)
   assert len(x['ids'])<=limit and (x['finish']['type']!='length' or len(x['ids'])==limit)
   if meth=='ar':continue
   tr=job/'rounds'/f.name;assert x['rounds_sha256']==sha(tr)
   rows=read(tr);before=1;hist=(.6,None);states={}
   for r in rows:
    k=r['k']; n=r['after']-r['before']
    assert r['before']==before and r['graph'] and r['wall_ns']>0 and 1<=k<=15 and r['verify_width']==k+1 and 1<=n<=k+1
    assert sum(r['bursts'])==k-1 and len(r['decisions'])==len(r['actions'])
    assert 0<=r['accepted']<=k
    if phase=='qualify':flush+=bool(r['ring_before'][2])
    if meth=='dv':
     assert r['gamma']==hist[0] and r['smooth']==hist[1],(before,hist,r['gamma'],r['smooth'])
     if phase=='qualify':
      stop=next((i for i,v in enumerate(r['dv_audit'],1) if v<r['gamma']),15)
      assert k==stop
    if meth=='specpp':
     assert k>=2 and r['decisions'][0]==2
     if phase=='qualify':
      p=1.
      for i,a,b,pr,acc,stop in r['spec_audit']:
       p*=pr
       assert abs(p-acc)<1e-5 and [a,b]==r['candidates'][i-1:i+1] and bool(stop)==(1-acc>ext['h'])
      assert k==(i if stop else 15)
    if ext:
     states[before]=hist
     hist=update(hist,r['accepted'],k,ext['alpha'])
    before=r['after']
   assert before==len(x['ids']) and len(rows)==x['rounds'];nround+=len(rows)
   if phase=='hi' and not rep and meth in cfg['mr_refs']:
    orig=w/'out'/f'{g}-highref-{d}-0'/'requests'/f.name
    if orig.exists() and read(orig)['ids']!=x['ids']:diff.append((key,meth))
   seen=set()
   for p in plan.get(phase,()):
    z=next((y for y in rows if y['before']>=p),None)
    if z is None or z['before'] in seen or z['before']>4080:continue
    pos=z['before'];seen.add(pos);u=read(job/'cross'/f'{g}-{key}-{meth}-{pos}.json')
    assert u['generated']==pos and u['source']==meth and u['device']==d and u['key']==key and u['epoch']==name
    assert p in u['plan'] and u['prefix']==ids(source[key]['input_ids']+x['ids'][:pos]) and u['position']==x['input_tokens']+pos-1 and u['state'] and u['seed_hash']
    if ext:assert tuple(u['dv_state'])==states[pos]
    if not ext and u['config']==cfg['pilot_main']:
     actual=set(r['method'] for r in (u['rows'][:-3] if phase=='smoke' else u['rows']))
     assert actual==set(methods)-({'fixed3'} if phase=='cost' else set())
     u=dict(u,config=methods)
    block(u,phase,methods,h);ns+=1
    if phase!='cost':
     br=next(t for t in u['rows'] if t['method']==meth) if meth in methods else None
     if br:assert br['output'][:z['after']-pos]==x['ids'][pos:z['after']] and z['k']==br['k'] and br['actions']==z['actions']
 assert set(files)==set((job/'requests').glob('*.json')) and len(files)==complete['requests']
 assert ns==len(list((job/'cross').glob('*.json')))
 if phase in plan:assert ns>0
 if phase=='qualify':assert flush>0
 return dict(phase=phase,band=g,device=d,requests=len(files),starts=ns,flush=flush,peak=read(job/'memory.json')['peak_mib'],rep=rep,protocol=h,rounds=nround,source_diff=diff,schedule=name)
if __name__=='__main__':print(audit(Path.cwd(),sys.argv[1]))
