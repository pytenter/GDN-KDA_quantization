from lib4 import *
from runner import dest,mode
def physical():
 z=Path(os.environ['P2_DRAFT'])/'model-mtp.safetensors'
 assert z.samefile(WT) and sha(z)==R8SHA
 card=os.environ['P4_ROLE']
 assert os.environ['CUDA_VISIBLE_DEVICES']==read(D/'manifest.json')['cards'][card]
 put(dest/'physical.json',dict(sha=R8SHA,actual=z.resolve(),pid=os.getpid(),role=card,start=time.time()))
def statekey(worker,b):
 from branches import digest
 pool=worker.req_to_token_pool
 slot=int(pool.translate_mamba_indices(pool.get_mamba_indices(b.req_pool_indices))[0])
 t=pool.mamba_pool.mamba_cache
 prefix=int(b.seq_lens[0])
 return digest(t.temporal[:,slot],*[v[:,slot] for v in t.conv],b.spec_info.topk_index,b.spec_info.hidden_states,
              pool.req_to_token[int(b.req_pool_indices[0]),:prefix])
def sample(c,out,s,b,checkpoint):
 import torch
 from branches import audit_scores
 v=c['proposed'].flatten();n=int(out.accept_lens[0]);generated=out.next_token_ids.flatten()[:n].tolist()
 ref=audit_scores(c,generated,n,16)
 assert torch.equal(v[1:],s.tokens.flatten()) and torch.isfinite(s.logits).all()
 ix=len(b.reqs[0].output_ids)
 assert c['positions'].flatten().tolist()==list(range(len(b.reqs[0].origin_input_ids)+ix-1,len(b.reqs[0].origin_input_ids)+ix+15))
 out.p2.update(prob=s.logits.float().softmax(-1).amax(-1).tolist(),candidate=v.tolist(),pred=ref['target'],state=checkpoint,before0=ix)
def check_train(d,key,item):
 assert d['cap']==192 and d['input_sha']==item['ling_sha256'] and len(d['ids'])==d['n']
 for r in d['trace']['rounds']:
  t=r['before'];l=r['L'];u=r['N']
  assert len(r['state'])==64 and r['before0']==t and r['candidate'][0]==d['ids'][t-1] and r['k']==15
  assert r['pred'][:u]==d['ids'][t:t+u] and len(r['prob'])==15 and all(0<=z<=1 for z in r['prob'])
  assert next((i for i in range(15) if r['candidate'][1+i]!=r['pred'][i]),15)==l
  if d['n']-t>=16:assert l+1==u
def go(run,inputs,meta,order,args):
 stage=os.environ['P4_STAGE'];role=os.environ['P4_ROLE'];todo=[r for r in rows(D/'jobs.csv') if r['stage']==stage]
 g=verify_engine(dest,role)
 if stage in ('cost','naturalA','naturalB'):
  import evaluate4
  return evaluate4.run_all(stage,todo,g,run,inputs,meta)
 by={r['key']:r for r in meta}
 if stage=='collectA':
  from qa_collect import validate
  panel=rows('fixed/panel.csv')
  ref={r['key']:r for r in rows('fixed/natural.csv') if r['repeat']=='1' and r['arm']=='A1'}
  history=labels()
 else:assert len(todo)==128==len(by) and set(by)=={r['key'] for r in todo}
 for i,j in enumerate(todo):
  key=j['key']
  if sealed(stage,key):continue
  if stage=='collectA':
   d=run(key,3,'main',4096);d.update(attempt=dest.name,q=Q);trace(d,g);match(d,key)
   sub=[r for r in panel if r['key']==key]
   validate(d,key,inputs[key],Q,sub,ref[key])
   for r in sub:
    a=int(r['anchor']);orig=history[key,a];assert orig['prefix_sha']==r['prefix_sha']
    z=read(dest/f'{key}-{a}.inc')
    assert z['chain']==orig['candidate_sha'] and z['L']==int(orig['L15'])
    assert len(z['prob'])==15 and all(len(v)==3 and min(v)>0 for v in z['timing'].values())
   files=[*dest.glob(key+'-*')]
  else:
   d=run(key,'Q','train',192);trace(d,g);check_train(d,key,by[key])
   files=[]
  path=dest/(d['rid']+'.json')
  seal(stage,key,dest,[path,*files],key=key,doc=str(path.relative_to(D)),n=d['n'],rounds=len(d['trace']['rounds']))
  print('P4 SEALED',stage,i+1,key,flush=True)
if __name__=='__main__':physical()
