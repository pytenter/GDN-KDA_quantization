from runner import *
def harvest(on,c,out,s,rid,key,i,b):
 import torch
 from branches import audit_scores
 x=torch.stack(on.x)
 assert x.shape==(14,s.carry.shape[-1]) and x.dtype==torch.bfloat16 and torch.isfinite(x).all()
 w=on.worker.target_worker.model_runner.model.lm_head.weight
 assert w.shape[1]==x.shape[1] and w.shape[0]==s.logits.shape[1]
 seq=c['proposed'].flatten()
 n=int(out.accept_lens[0]);accepted=out.next_token_ids.flatten()[:n].tolist()
 t=audit_scores(c,accepted,n,16)
 assert torch.equal(seq[1:],s.tokens.flatten()) and torch.isfinite(s.logits).all()
 pos=len(b.reqs[0].output_ids)
 assert int(c['positions'].flatten()[0])==len(b.reqs[0].origin_input_ids)+pos-1
 err=0.
 if i==0:
  for j in range(14):
   z=torch.mm(x[j:j+1],w.T)[0].float()
   err=max(err,(z-s.logits[j+1]).abs().max().item())
   assert int(z.argmax())==int(seq[j+2])
  assert err==0,err
 folder=dest/key;folder.mkdir(exist_ok=True)
 torch.save(x.cpu(),folder/('%d.pt'%i))
 out.p2.update(candidate=seq.tolist(),pred=t['target'],xerr=err,width=x.shape[1],before0=pos)
def collect_data(key,path,doc,item):
 import torch
 xs=[];ys=[];n=1
 for ix,r in enumerate(doc['trace']['rounds']):
  assert r['before']==r['before0']==n and r['candidate'][0]==doc['ids'][n-1]
  u=r['N'];L=r['L'];assert 1<=u<=L+1 and r['pred'][:u]==doc['ids'][n:n+u]
  size=min(14,L+1,u)
  y=[int(r['candidate'][j+1]==r['pred'][j]) for j in range(size)]
  assert y==[int(j<L) for j in range(size)]
  x=torch.load(dest/key/('%d.pt'%ix),weights_only=True)
  xs.append(x[:size].clone());ys.extend(y);n+=u
 assert n==doc['n'] and xs and len(ys)>0
 tmp=path.with_suffix('.part')
 torch.save(dict(features=torch.cat(xs),labels=torch.tensor(ys,dtype=torch.long),fold=int(item['fold'])),tmp)
 tmp.replace(path.with_suffix('.pt'))
 put(path,doc)
 put(Path('raw/train')/(key+'.json'),dict(key=key,fold=item['fold'],n=n,width=xs[0].shape[1],positions=len(ys),positive=sum(ys),json=h(path.read_bytes()),head=h(path.with_suffix('.pt').read_bytes()),attempt=dest.name))
 print('TRAIN SEALED',key,len(ys),flush=True)
