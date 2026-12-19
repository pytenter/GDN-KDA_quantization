"""Private verification and conditional execution. Only selected redacted evidence is exported."""
from src.shared import read,write,rows,sha,put,save
from src.joint_check import check,METHODS
from pathlib import Path
from collections import Counter,defaultdict
import sys,hashlib,array,os
def digest(a):return hashlib.sha256(array.array('I',a).tobytes()).hexdigest()
def env(job,phase):
 p=Path('ops')/job
 assert int(p.with_suffix('.rc').read_text())==int((p/'exit.rc').read_text())==0
 assert read(p/'pass.json')==dict(ok=True,n=16 if phase=='replay' else 128)
 assert (p/'warm.json').exists() and (p/'source.sha').read_bytes()==Path('source.sha').read_bytes()
 a=read(p/'manifest.json');b=read('private/parent/manifest.json')
 for k in ('gpu','uuid','torch','triton','sglang','python','cuda','route','splits','numeric','argv','loaded','block'):assert a[k]==b[k]
 assert a['mode']==('opt' if phase=='replay' else 'closed')
 e=read(p/'loaded.json');old=read('private/parent/loaded.json')
 assert e['same_embed'] and e['same_head'] and e['dtype']=='torch.bfloat16'
 sources={k:v['sha256'] for k,v in e.pop('sources').items()}
 common=set(sources)&set(old['sources'])
 assert len(common)>100 and all(sources[k]==old['sources'][k]['sha256'] for k in common if k.startswith('sglang.') or k in ('grouped','numeric','numeric_mla'))
 state=read(p/'state.json');graphs=read(p/'graphs.json')
 assert state==read('private/parent/state.json') and state['fold_on_commit'] and state['buffers']['temporal']['dtype']=='torch.float32'
 assert graphs['splits']==16 and len(graphs['states'])==15
 assert all(graphs['kda_captures'][str(w)]>=18 for w in range(2,17))
 assert len(graphs['grouped'])==90
 for k in ['loaded','block','uuid','argv']:a.pop(k)
 argv=b['argv'][:]
 for k in ['--model-path','--speculative-draft-model-path']:argv[argv.index(k)+1]='<'+k[2:]+'>'
 a.update(argv=argv,job=job,device=hashlib.sha256(b['uuid'].encode()).hexdigest(),source=sha(p/'source.sha'),log=sha(p/'engine.log'),weights=sha('private/weights.sha'),mtp=Path('frozen/mtp.sha').read_text().splitlines(),loaded=e,sources=sources,common=len(common),state=state,graphs={k:v for k,v in graphs.items() if k!='states'},extension=read(p/'draft-route.json'))
 return a
def check_stage(phase,job,d,partial=False):
 replay=phase=='replay'
 band='8K' if phase=='8K' else '32K'
 methodset=tuple(METHODS)+('P1','P3') if replay else METHODS
 meta={r['key']:r for r in rows('results/inputs.csv') if r['group']=='speed'+band[:-1]}
 inp=read('private/inputs.json');bank=read('frozen/short.json')
 assert len(meta)==16 and len(inp)==32
 assert sha('frozen/short.json')==read('results/prior.json')['sources']['short.json']
 prev={t['prefix_sha']:t for t in rows('results/prior_actions.csv')}
 requests=[];events=[];shots=[];seen=set();unique=set();agg=defaultdict(Counter);prior_seen=set()
 counters=Counter();errors=[];physical=0;rel=[]
 plan=None if replay else read('ops/'+job+'/plan.json')
 if not partial:
  summary=env(job,phase)
  put(d/(phase+'_environment.json'),summary)
 for key,m in meta.items():
  ref=read('private/reference/r1-'+key+'-A1.json')
  assert m['ling_sha256']==ref['input_sha']==digest(inp[key])
  scan=Path('private/scan')/('scan-'+key+'.json');seal=read(scan.with_suffix('.sha'))
  assert sha(scan)==seal['sha']
  for method,rep in ([('P3',0)] if replay else [(l,i) for l in METHODS for i in [1,2]]):
   f=Path('raw')/(('opt-'+key if replay else 'closed-'+key+'-'+method+'-'+str(rep))+'.json')
   if partial and not f.with_suffix('.sha').exists():continue
   o=read(f.with_suffix('.sha'));assert o['sha']==sha(f)
   x=read(f)
   assert x['ids']==ref['ids'] and x['input_sha']==ref['input_sha'] and digest(x['ids'])==x['output_sha']
   assert x['n']==len(ref['ids'])==x['decode_n']+1 and x['first_n']==1 and x['finish']==ref['finish'] and x['cap']==4096
   assert x['decode_ns']==x['total_ns']-x['ttft_ns']>0
   run=o['dir' if replay else 'job']
   tr=x['trace'];ts=tr['rounds']
   row=dict(key=key,band=band,fold=int(m['fold']),entropy=m['entropy'],prompt_id=m['prompt_id'],input_sha=x['input_sha'],output_sha=x['output_sha'],n=x['n'],length=x['input_len'],end=x['finish']['type'],rounds=len(ts),job=run,receipt=o['sha'],peak=tr['peak'],reserved=tr['reserved'],a1_equal=1)
   assert row['length']==len(inp[key])
   pos=1
   for r in ts:
    k=r['k']
    assert r['draft']==r['fold']==r['extend']==1 and r['ext_split']==16
    assert r['target_launch']==r['rows']==r['w']==r['ext_w']==k+1
    assert r['before']==pos and 1<=r['N']<=r['logical']==r['L']+1<=k+1
    pos+=r['N']
    if pos<x['n']:assert r['logical']==r['N']
    if replay:assert k==3 and not r['actions']
    else:
     errors+=check(bank,meta,key,method,k,r['actions'],r['obs'],r['values'],r.get('decision_at'))
     counters[method+'_k'+str(k)]+=1
   assert pos==x['n']
   if not replay:
    seq=x['seq'];assert seq not in seen and plan['jobs'][seq]==[key,method,rep] and o['sig']==plan['signature']
    seen.add(seq)
    assert x['method']==method and x['key']==key and x['rep']==rep
    row.update({k:x[k] for k in ('seq','rep','method','start','ts','pre','post','decode_ns','decode_n','ttft_ns','total_ns')})
    agg[method].update(N=pos-1,ns=x['decode_ns'],n=1,rounds=len(ts))
    cols='before k w L N draft fold ext_split actions obs values decision_at target_launch'.split()
    events.append(dict(seq=seq,key=key,method=method,rep=rep,columns=cols,data=[[r.get(k) for k in cols] for r in ts]))
   else:
    assert list(o['receipts'])==list(seal['receipts'])
    assert o['signature']==read('ops/'+job+'/job.json')['seal']
    for n,h in o['receipts'].items():
     p=Path('ops')/run/(f.stem+'-'+n+'.json')
     a=scan.resolve().parent.parent/'ops'/seal['dir']/(scan.stem+'-'+n+'.json')
     assert sha(p)==h and sha(a)==seal['receipts'][n]
     z=read(p);prior=read(a);q=z['prefix_sha']
     assert z['ok'] and q==prior['prefix_sha']==digest(inp[key]+x['ids'][:int(n)])
     assert z['turn']==prior['turn'] and z['pos']==prior['pos']==int(n) and z['strict']==(z['remaining']>4)
     z.update(receipt=h,physical_equal=int(prior['snapshot']==z['snapshot']))
     physical+=z['physical_equal']
     refs={v['k']:v for v in prior['branches'] if v['code']=='Q' and v['kind']=='check'}
     wall=set();checks=set()
     for v in z['branches']:
      k=v['k'];l=v['policy'];assert l in methodset
      assert k+1==v['width']==v['ext']==v['launched'] and not v['forced']
      assert 1<=v['N']<=v['n']==v['L']+1<=k+1
      errors+=check(bank,meta,key,l,k,v['actions'],v['obs'],v['values'],v['gate'])
      refk=refs[k]
      assert all(v[c]==refk[c] for c in ('N','L','raw_hash'))
      if v['kind']=='check':
       assert all(v[c]==refk[c] for c in ('chain','score_sha','state','conv','target_kv','draft_kv','next_seed')),(key,n,l)
       rel.append(v['ref']['rel_l2']);checks.add(l)
      else:
       assert z['strict'] and v['kind']=='wall' and (q,l,v['rep']) not in unique
       unique.add((q,l,v['rep']));wall.add((l,v['rep']))
       if l=='Joint':assert k==int(prev[q]['joint']) and v['N']==int(prev[q]['N'])
       if l in ('DF0','OF1'):assert k==int(prev[q][l.lower()])
       agg[l].update(N=v['N'],ns=v['wall_ns'],rounds=1)
     assert checks==set(methodset) and len(wall)==18*int(z['strict'])
     if z['strict']:prior_seen.add(q)
     shots.append(z)
   requests.append(row)
 if partial:
  print(phase,'sealed',len(requests),'strict',len(prior_seen),'cpu',len(errors),'max',max(errors,default=0))
  return
 assert len(requests)==(16 if replay else 128)
 if replay:
  assert len(shots)==126 and prior_seen==set(prev) and len(unique)==2232 and max(rel)<1.e-4
  save(d/'replay_branches.jsonl.gz',shots)
  smoke=[read(f) for f in sorted((Path('ops')/job).glob('smoke-*.json'))]
  assert len(smoke)==12 and all(v['ok'] for v in smoke)
  save(d/'smoke.jsonl.gz',smoke)
 else:
  assert seen==set(range(128)) and all(c['n']==32 for c in agg.values())
  requests.sort(key=lambda x:x['seq']);events.sort(key=lambda x:x['seq'])
  for i,r in enumerate(requests[:64]):
   u=requests[-i-1];assert r['key']==u['key'] and r['method']==u['method'] and r['rep']==1 and u['rep']==2
  save(d/(phase+'_rounds.jsonl.gz'),events)
 write(d/(phase+'_requests.csv'),requests)
 ok=None
 if phase=='32K':
  j=agg['Joint'];ok=all(j['N']*agg[m]['ns']>j['ns']*agg[m]['N'] for m in METHODS[:-1])
 decision=dict(phase=phase,job=job,n=len(requests),measurements=len(unique),cpu_checks=len(errors),max_error=max(errors),max_l2=max(rel,default=None),same_physical=physical if replay else None,strict=len(prior_seen),metrics=dict(agg),actions=counters,activate_8K=ok)
 put(d/(phase+'_gate.json'),decision)
 print(decision,flush=True)
 if phase=='replay':put('frozen/replay.pass',decision)
 if ok:put('frozen/online32.pass',decision)
if __name__=='__main__':
 phase,job=sys.argv[1:3]
 check_stage(phase,job,Path('results'),len(sys.argv)>3)
