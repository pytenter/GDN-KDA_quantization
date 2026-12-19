"""Export only hashes, numeric features, branch timings and counters from private raw files."""
from shared import *
import sys,math,os,array
def ids(t):return hashlib.sha256(array.array('I',t).tobytes()).hexdigest()
def export(phase,target):
 target.mkdir(parents=True,exist_ok=True)
 meta=rows('results/inputs.csv')
 inputs=read('private/inputs.json')
 assert len(meta)==len(inputs)==32
 plans=read('results/anchors.json')
 req=[];records=[];starts=[];links=[];jobs=set()
 for m in meta:
  key=m['key'];p=Path('raw')/f'{phase}-{key}.json'
  if not p.with_suffix('.sha').exists():continue
  ok=read(p.with_suffix('.sha'));assert sha(p)==ok['sha']
  job=ok['dir'];jobs.add(job)
  x=read(p);ref=read('private/reference/r1-'+key+'-A1.json')
  assert x['ids']==ref['ids'] and ids(x['ids'])==x['output_sha'] and x['finish']==ref['finish']
  assert m['ling_sha256']==x['input_sha']==ids(inputs[key])
  info=dict(key=key,prompt_id=m['prompt_id'],fold=int(m['fold']),band=m['group'][5:]+'K',entropy_class=m['entropy'])
  ts=x['trace']['rounds'];n=x['n']
  req.append(dict(**info,job=job,receipt=ok['sha'],signature=ok['signature'],input_sha=x['input_sha'],output_sha=x['output_sha'],n=n,length=x['input_len'],end=x['finish']['type'],rounds=len(ts),peak=x['trace']['peak']))
  past=[];pos=1
  digest=hashlib.sha256(array.array('I',inputs[key]+x['ids'][:pos]).tobytes())
  for j,t in enumerate(ts):
   assert pos==t['before'] and t['k']==3 and t['w']==t['rows']==t['ext_w']==4 and t['fold']==1 and t['ext_split']==16
   L,N=t['L'],t['N'];end=pos+N==n
   assert 1<=N<=L+1<=4 and (end or N==L+1)
   sig=digest.hexdigest()
   if phase=='scan':
    r=dict(**info,round_id=j,pos=pos,ctx=x['input_len']+pos-1,prefix_sha=sig,k=3,L=L,N=N,remaining=n-pos,terminal=int(end),clip=int(N<L+1),mask2=int(not end or N>2),mask3=int(not end or N>3))
    r.update(zip(hist_names,hist(past)))
    ps=[];ls=0
    for i,(one,two,pm,gap,ent,logp) in enumerate(t['short'],1):
     assert 0<=two<=one<=1.00001 and abs(one-two-pm)<1e-5 and abs(math.log(one)-logp)<1e-5
     assert min(gap,ent)>=-1e-6
     ps.append(one);ls+=logp
     for k,v in zip(('p','second','pmargin','gap','entropy','logp','logsum','pmin','pmean'),[one,two,pm,gap,ent,logp,ls,min(ps),sum(ps)/i]):r[k+str(i)]=v
    records.append(r)
   if str(pos) in ok['receipts']:
    f=Path('ops')/job/f'{phase}-{key}-{pos}.json'
    assert sha(f)==ok['receipts'][str(pos)];z=read(f)
    assert z['ok'] and z['pos']==pos and z['turn']==j and z['prefix_sha']==sig
    z.update(info)
    if phase=='scan':
     three=next(b for b in z['branches'] if b['kind']=='check' and b['preset']==3)
     assert (three['L'],three['N'])==(L,N)
     assert max(abs(b-c) for a,q in zip(t['short'],three['short']) for b,c in zip(a,q))<1e-5
    starts.append(z)
   digest.update(array.array('I',x['ids'][pos:pos+N]).tobytes())
   past.append(t);pos+=N
  assert pos==n and len(ok['receipts'])==len(plans[key]['positions'])
 if not req:print('No sealed cases');return
 assert len({k['signature'] for k in req})==1
 for name in sorted(jobs):
  f=Path('ops')/name;v=read(f/'manifest.json')
  env={k:v[k] for k in ('gpu','torch','triton','sglang','python','cuda','start','route','splits','numeric','mode')}
  assert env['splits']==16 and env['numeric']=='aligned' and env['gpu']=='NVIDIA GeForce RTX 4090'
  env.update(device=hashlib.sha256(v['uuid'].encode()).hexdigest(),tag=name,source=sha(f/'source.sha'),exit=(f/'exit.rc').read_text().strip() if (f/'exit.rc').exists() else None,graphs=read(f/'graphs.json'),state=read(f/'state.json'),controller=read(f/'controller.json'),modules={k:a['sha256'] for k,a in read(f/'loaded.json')['sources'].items()})
  links.append(env)
  (target/(name+'.sha')).write_bytes((f/'source.sha').read_bytes())
 put(target/(phase+'_environment.json'),links)
 if records:save(target/'trajectory.jsonl.gz',records)
 save(target/(phase+'_branches.jsonl.gz'),starts)
 write(target/(phase+'_requests.csv'),req)
 print(phase,len(req),len(records),len(starts),{x['tag']:x['exit'] for x in links})
if __name__=='__main__':export(sys.argv[1],Path(sys.argv[2]))
