"""On-server verification. Export aggregates, timings and hashes, never raw token IDs."""
from shared import *
import sys,math,os,array
from collections import Counter
def ids(t):return hashlib.sha256(array.array('I',t).tobytes()).hexdigest()
def meta():
 a=rows('results/inputs.csv');m={r['key']:r for r in a}
 assert len(m)==len(a)==32
 return m
def check(key,x,inputs):
 ref=read('private/reference/r1-'+key+'-A1.json')
 assert ref['input_sha']==x['input_sha']==ids(inputs[key])
 assert x['ids']==ref['ids'] and ids(x['ids'])==x['output_sha'] and x['finish']==ref['finish']
 assert x['cap']==4096 and x['first_n']==1 and x['n']==len(x['ids'])
 ts=x['trace']['rounds'];pos=1
 for j,t in enumerate(ts):
  k=t['k']
  assert 1<=k<=3 and t['w']==t['rows']==t['ext_w']==k+1 and t['ext_split']==16 and t['extend']==t['fold']==1
  assert t['before']==pos and 1<=t['N']<=t['logical']==t['L']+1<=k+1
  pos+=t['N']
  if pos<x['n']:assert t['logical']==t['N']
 assert pos==x['n'] and x['n']-1==x['decode_n']
 return ts
def env(job):
 f=Path('ops')/job
 v=read(f/'manifest.json')
 env={k:v[k] for k in ('gpu','torch','triton','sglang','python','cuda','start','route','splits','numeric','mode')}
 assert env['splits']==16 and env['numeric']=='aligned' and env['gpu']=='NVIDIA GeForce RTX 4090'
 old=Path('private/scan').resolve().parent/'ops'/'pair02'
 ref=read(old/'manifest.json')
 for k in ('argv','gpu','uuid','torch','triton','sglang','python','cuda','route','splits','numeric','loaded'):assert v[k]==ref[k],k
 e=read(f/'loaded.json')
 assert e['same_embed'] and e['same_head'] and e['dtype']=='torch.bfloat16'
 prev=read(old/'loaded.json')['sources']
 hashes={name:d['sha256'] for name,d in e['sources'].items() if name.startswith('sglang.') or name in ('grouped','numeric','numeric_mla','runner')}
 assert sum(name in prev for name in hashes)>100
 for name,a in hashes.items():
  if name in prev:assert a==prev[name]['sha256'],name
 graphs=read(f/'graphs.json');graphs['states']=sorted(map(int,graphs['states']))
 assert graphs['splits']==16 and graphs['states']==list(range(1,16))
 route=read(f/'draft-route.json')['captures']
 assert all(r['split']==16 and r['causal'] and r['mla'] for r in route.values())
 state=read(f/'state.json');assert state['cache_len']==32 and state['fold_on_commit'] and state['buffers']['temporal']['dtype']=='torch.float32'
 flags=list(v['argv'])
 for s in ('--model-path','--speculative-draft-model-path','--host','--port'):flags[flags.index(s)+1]='<local>'
 status=(f/'exit.rc').read_text().strip() if (f/'exit.rc').exists() else None
 return dict(env,device=hashlib.sha256(v['uuid'].encode()).hexdigest(),tag=job,source=sha(f/'source.sha'),log=sha(f/'engine.log'),exit=status,graphs=graphs,state=state,controller=read(f/'controller.json'),modules=hashes,argv=flags,weights=sha('private/weights.sha'))
def export(phase,target):
 target.mkdir(parents=True,exist_ok=True)
 plans=read('results/anchors.json');m=meta();inputs=read('private/inputs.json');assert set(inputs)==set(m)
 req=[];seq=[];starts=[];jobs=set();sign=set();nat=phase in ('natural','closed')
 for seal in sorted(Path('raw').glob(phase+'-*.sha')):
  ok=read(seal);path=seal.with_suffix('.json');assert sha(path)==ok['sha']
  x=read(path);key=x['rid'].split(':')[1];ts=check(key,x,inputs)
  job=ok['job' if nat else 'dir'];jobs.add(job)
  sig=ok['sig' if nat else 'signature'];sign.add(sig)
  p=m[key];assert p['ling_sha256']==x['input_sha']
  f=Path('ops')/job
  info=dict(key=key,prompt_id=p['prompt_id'],band=p['group'][5:]+'K',entropy=p['entropy'],fold=int(p['fold']))
  r=dict(**info,job=job,receipt=ok['sha'],signature=sig,input_sha=x['input_sha'],output_sha=x['output_sha'],n=x['n'],length=x['input_len'],end=x['finish']['type'],rounds=len(ts),peak=x['trace']['peak'],reserved=x['trace']['reserved'],a1_equal=1)
  req.append(r)
  if nat:
   assert key==x['key'] and x['decode_ns']+x['ttft_ns']==x['total_ns']
   plan=read(f/'plan.json');assert plan['signature']==sig and plan['jobs'][x['seq']]==[key,x['method'],x['rep']]
   r.update({k:x[k] for k in ('method','rep','seq','start','ts','ttft_ns','total_ns','decode_ns','decode_n')})
   for i,stage in enumerate(('pre','post')):
    for label,t in zip(['temp','sm','memclock','power','used'],x[stage]):r[stage+'_'+label]=t
   fields='before k w L N draft fold ext_split'.split()
   series=[[t[k] for k in fields]+[t.get('actions',[])] for t in ts]
   seq.append(dict(seq=x['seq'],key=key,method=x['method'],rep=x['rep'],columns=fields+['actions'],data=series))
  else:
   assert p['group']=='speed32' and all(t['k']==3 for t in ts)
   assert [int(s) for s in ok['receipts']]==plans[key]['positions']
   by={t['before']:j for j,t in enumerate(ts)}
   for pos,h in ok['receipts'].items():
    loc=f/f'{phase}-{key}-{pos}.json';assert sha(loc)==h
    z=read(loc);i=int(pos);assert z['turn']==by[i] and z['pos']==i and i+x['input_len']-1==z['prefix']
    assert z['ok'] and z['prefix_sha']==ids(inputs[key]+x['ids'][:i]) and z['remaining']==x['n']-i and z['history']==hist(ts[:z['turn']])
    assert not any('target' in b or 'ids' in b for b in z['branches'])
    starts.append(dict(z,**info,receipt=h))
 if not req:print('no sealed records');return
 assert len(sign)==1
 links=[];smokes=[];cu=[]
 for job in sorted(jobs):
  f=Path('ops')/job
  links.append(env(job));(target/(job+'.sha')).write_bytes((f/'source.sha').read_bytes())
  if not nat:
   for pp in sorted(f.glob('smoke-*.json')):
    rec=read(pp);assert rec['ok']
    smokes.append(rec)
   for pp in sorted(f.glob('kin-*.json')):
    t=read(pp)
    t['events']=[a[:3]+['DtoH' if 'dtoh' in a[3].lower() else 'other'] for a in t['events']]
    cu.append(t)
 if smokes:save(target/(phase+'_smoke.jsonl.gz'),smokes)
 if cu:save(target/(phase+'_cupti.jsonl.gz'),cu)
 save(target/(phase+('_rounds' if nat else '_branches')+'.jsonl.gz'),seq if nat else starts)
 write(target/(phase+'_requests.csv'),req);put(target/(phase+'_environment.json'),links)
 print(phase,len(req),len(starts),len(smokes),len(cu),sum(r['n'] for r in req),[(x['tag'],x['exit']) for x in links])
if __name__=='__main__':export(sys.argv[1],Path(sys.argv[2]))
