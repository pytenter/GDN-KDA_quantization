from plan01 import *
from collections import Counter
def engine(m,t,partial):
 authority()
 w=root(m);p=path(m,t);q=getplan(m,t)
 assert not list(p.glob('*.divergence.json'))
 a=rd(p/'manifest.json');d=sha(w/'plans'/(t+'.json'))
 assert (w/'plans'/(t+'.sha')).read_text().strip()==d==a['protocol']
 assert a['gpu_uuid']==os.environ['P01_UUID'] and a['gpu']=='NVIDIA GeForce RTX 4090' and a['sglang']=='0.5.19'
 assert a['model']==rd(R/'identity.json')['models'][m]['model']
 assert a['ring']==32 and a['natural_stop'] and a['seed']==1 and a['kmax']==15
 assert rd(p/'controller.json')==rd(w/'frozen.json') and a['controller']==sha(p/'controller.json')
 assert a['code_sha256']==sha(w/'src/online3.py') and a['schedule']==t and a['executions']==q['jobs'] and a['methods']==q['methods']
 ar=t.endswith('AR');qa=t.startswith('qual')
 assert a['p0']==dict(fix='aligned2',stage='ar' if ar else 'p1check' if qa else 'm1formal',device=0)
 assert a['cap']==(128 if qa else 4096)
 if not partial:assert rd(p/'complete.json')==dict(passed=True,suite='ar' if ar else 'online',requests=len(q['jobs']))
 v=rd(p/'physical.json');assert v['buffers']['temporal']['dtype']=='torch.float32' and v['ring_length']==32 and v['state_kv_dtype']=='torch.bfloat16'
 args=a['argv'];assert '--disable-cuda-graph' not in args and '--disable-radix-cache' in args
 def get(k):return args[args.index('--'+k)+1]
 assert get('linear-replayssm-cache-len')=='32' and get('dtype')=='bfloat16' and get('tp-size')==get('random-seed')==get('max-running-requests')=='1'
 assert json.loads(get('cuda-graph-config'))['decode']['backend']=='full'
 assert Path(get('model-path')).name=='Qwen3.5-'+m
 if ar:assert '--speculative-algorithm' not in args
 else:
  assert get('speculative-num-steps')=='15' and get('speculative-num-draft-tokens')=='16' and get('speculative-algorithm')=='NEXTN' and get('speculative-eagle-topk')=='1'
  assert rd(p/'mtp_check.json')==rd(R/'identity.json')['models'][m]['mtp'][0]
  cap=rd(p/'captures.json');g=rd(p/'graphs.json');z=rd(p/'target-path.json')
  assert cap['target']==g['target_split_count']==g['draft_extend_split_count']==z['split_count']==32
  assert g['ring']==32 and g['real_and_graph_batch']==1 and not g['adaptive_controller']
  assert g['target_widths']==g['draft_extend_widths']==cap['widths']==cap['extend']==list(range(2,17))
  assert z['route']=='grouped' and z['partial_dtype']=='torch.float32'
  assert {(v['layer'],v['query_rows']) for v in z['dispatch_shapes'] if v['kv_dtype']==v['query_dtype']=='torch.bfloat16' and v['batch']==1}=={(l,j) for l in range(3,32,4)for j in range(2,17)}
  assert rd(p/'draft_kv.json')['dtype']=='torch.bfloat16' and rd(p/'action-parity.json')['passed']
  if qa:
   assert rd(p/'eager-graph.json')['pass_all'] and rd(p/'numeric.json')['tie']==[0,1,0]
   assert rd(p/'switches.json')['exhaustive']==480 and rd(p/'p12_checks.json')['comparisons']==2*2*15*69
 return d
def validate(m,t,partial=False,emit=None):
 p=path(m,t);q=getplan(m,t);qa=t.startswith('qual');ar=t.endswith('AR')
 d=engine(m,t,partial)
 expected=[x for x in rows(m) if x['stage']==t]
 actual={f.name for f in (p/'requests').glob('*.json')};wanted=[rid(x)+'.json' for x in expected]
 assert actual==set(wanted[:len(actual)]) and (partial or len(actual)==len(expected))
 if not partial and not ar:
  warm=set()
  for g in ['speed8','speed32']:
   aa=list(dict.fromkeys(x['method']for x in expected if band(x)==g))
   warm.update(f'early:{g}:warm-{g}:{a}:0.json' for a in aa)
   if not qa:warm.add(f'early:{g}:warm-long-{g}:{aa[0]}:0.json')
  files={f.name for f in (p/'rounds').glob('*.json')}
  assert not (files-actual-warm) and files-warm==actual
  for name in files & warm:assert all(x['rid']+'.json'==name for x in rd(p/'rounds'/name))
 tok=rd(root(m)/'input-tokens.json')
 proto=sha(R/'protocol.json');sig=rd(R/'protocol.json')['models'][m]
 assert sig['tokens']==sha(root(m)/'input-tokens.json') and sig['frozen']==sha(root(m)/'frozen.json')
 sums=Counter();proof=[]
 for j in expected[:len(actual)]:
  key=j['unit'];a=j['method'];f=rid(j)+'.json'
  x=rd(p/'requests'/f);expect(x,j,proto)
  assert x['phase']==('qual' if qa else 'run') and x['protocol']==d and x['run_id']==R.name
  assert x['rid']==rid(j) and x['group']==band(j) and x['key']==key and x['method']==a and x['repeat']==int(j['rep'])
  assert q['meta'][f"{key}:{a}:{j['rep']}"]==j
  rf=path(m,'qualAR' if qa else 'AR')/'requests'/f"early:{band(j)}:{key}:ar:0.json"
  ref=rd(rf);n=len(x['ids']);stop=x['finish']['type']
  assert x['ids']==ref['ids'] and x['finish']==ref['finish'] and x['input_tokens']==len(tok[key]['input_ids'])
  assert x['input_sha256']==ref['input_sha256']==ih(tok[key]['input_ids'])==tok[key]['input_sha256']
  assert stop in ('stop','length') and 1<=n<=int(j['cap']) and (stop!='length' or n==x['limit'])
  assert not set(x['ids'][:-1])&{248044,248046}
  if stop=='stop':assert x['ids'][-1] in (248044,248046)
  sums[stop]+=1;sums['requests']+=1;sums['tokens']+=n
  pts=x['packets'];assert pts[0]==[1,x['first_packet']] and pts[-1][0]==n
  assert all(v[0]>u[0] and v[1]>=u[1] for u,v in zip(pts,pts[1:]))
  assert x['end']>=pts[-1][1] and x['first_packet']>x['start'] and x['seconds']==x['end']-x['start'] and x['decode_seconds']==x['end']-pts[0][1] and x['ttft']==pts[0][1]-x['start']
  hist=x['graph_histogram'];rs=[]
  proof.append((j['job_id'],sha(p/'requests'/f),x.get('rounds_sha256','')))
  if ar:assert hist.get('DECODE/1/1',0)>=n-1 and not hist.get('DECODE/1/0',0)
  else:
   ff=p/'rounds'/f; assert sha(ff)==x['rounds_sha256']
   rs=rd(ff);pos=1;ring=[0,0,0]
   assert x['non_emitting_rounds']>=0 and x['verify_count']==x['rounds']+x['non_emitting_rounds'] and len(rs)==x['rounds']
   for i,y in enumerate(rs):
    k,l=y['k'],y['accepted'];dn=y['after']-pos
    assert y['rid']==rid(j) and y['key']==key and y['method']==a and y['group']==band(j)
    assert y['graph'] and y['verify_width']==k+1 and 2<=k<=15 and y['before']==pos
    assert 1<=dn<=l+1<=k+1 and (dn==l+1 or y['after']==n)
    assert sum(y['bursts'])==y['draft_graph_steps']==k-1 and y['sync_ns']>=0 and y['switch_ns']>=0 and y['wall_ns']>0
    sums['rounds']+=1;sums['first' if not l else 'full' if l==k else 'partial']+=1;sums['change']+=int(y['changed_width'])
    if a.startswith('fixed'):
     assert k==FIX[m][j['dataset']] and not y['decisions'] and not y['actions'] and y['bursts']==[k-1]
    else:
     assert a in (FULL,STATIC,FORCE,SHUF)
     side=y['side_k'];assert y['bursts']==[1]*(k-1) and y['decisions']==list(range(1,side)) and y['sync_ns']>0
     raw=y['raw_words']
     # p12_extend belongs to the most recent positive prediction, not necessarily the last forced decision.
     positive=[z for z in raw if z>0]
     assert y.get('p12_extend')==((positive[-1]>15) if positive else None)
     check_moves(raw,y['actions'],side,a==SHUF,raw[-1]>15 if a==SHUF else y['p12_extend'])
     if a==FORCE:
      assert k==15 and len(y['p1b'])==15 and all(0<=v<=1 for v in y['p1b'])
     else:assert k==side
     if a==STATIC:assert k==5
     if a==SHUF:
      assert y['plan_index']==i and k==q['schedules'][rid(j)][i]
      sums['overrides']+=sum((b if b<=15 else b-15)!=e for b,e in zip(y['raw_words'],y['actions']))
     if qa:
      assert len(y['switch_checks'])==len(y['raw_words'])
      assert all(v['action']==(b if b<=15 else b-15) for v,b in zip(y['switch_checks'],y['raw_words']))
    if qa:
     r,b,h=ring;h=int(h or r>16);assert y['ring_before']==[r,b,h]
     z=x['input_tokens']+pos-1
     assert y['verify_positions']==list(range(z,z+k+1)) and y['candidates'][0]==x['ids'][pos-1]
     ll=next((j0 for j0,(s,v) in enumerate(zip(y['candidates'][1:],y['argmax'])) if s!=v),k)
     assert ll==l and y['raw_emitted']==y['argmax'][:l+1] and y['raw_emitted'][:dn]==x['ids'][pos:pos+dn]
     r2=l+1 if h else r+l+1;b2=(b+r)%32 if h else b
     ring=[r2,b2,int(r2+2*(k+1)>32)]
     assert y['ring_after']==ring and (r2+b2)%32==(pos+l)%32
     sums['flush']+=h
    pos=y['after']
   assert pos==n and sum(r['accepted']for r in rs)==x['accepted'] and sum(r['k']for r in rs)==x['proposed']
   assert sum(len(r['decisions'])for r in rs)==x['decisions'] and x['graph_steps']==x['draft_steps']==x['proposed']-len(rs)
  if emit is not None:emit(j,x,rs)
 if partial:return
 if qa and not ar:
  branches=[rd(f) for f in sorted(p.glob('branch_*.json'))]
  assert all(b['candidate_prefix'] and b['accepted'] and b['matched_controls'] and b['restored'] and b['history'] for b in branches)
  for g in ('speed8','speed32'):
   sub=[b for b in branches if b['group']==g]
   assert len({w for b in sub for w in b['widths']})>=5 and any('long' in b['unit'] for b in sub)
  assert all(sums[k]>0 for k in ['stop','length','flush','full','first','partial','change','overrides']),sums
  same(R/'checks'/f'{m}_qualified.json',dict(counts=dict(sums),snapshots=len(branches),widths=sorted({v for b in branches for v in b['widths']}),quality=True))
 same(R/'checks'/f'{m}_{t}.json',dict(counts=dict(sums),ledger=digest(blob(proof)),manifest=sha(p/'manifest.json'),verified=True))
 print('validated',m,t,dict(sums),flush=True)
