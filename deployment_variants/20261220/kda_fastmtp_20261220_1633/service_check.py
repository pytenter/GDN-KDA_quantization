import verified,torch,json,sys,os
from pathlib import Path
from ling_head import load_ling,sha
from runner import put,read
from collection import diff
from torch.nn import functional as F
import instrument
@torch.inference_mode()
def go(root):
 model=load_ling(os.environ['P2_TARGET'],os.environ['BASE'],'cuda','frozen')
 result=[]
 raw=Path(root)
 for i in range(3):
  k='short'+str(i)
  a=torch.load('private/probe/'+k+'.pt',map_location='cuda',weights_only=True)
  b=torch.load(raw/(k+'.pt'),map_location='cuda',weights_only=True)
  print('schema',k,{n:tuple(v.shape) if torch.is_tensor(v) else v for n,v in b.items()},flush=True)
  p=a['prompt_len'];pos=torch.arange(p,device='cuda');t=a['ids'][1:p+1];h=a['h'][:p]
  assert torch.equal(t,b['ids'].flatten()) and torch.equal(pos,b['pos'].flatten())
  assert torch.equal(h,b['h']),diff(h,b['h'])
  assert torch.equal(b['k'].reshape(p,-1)[:,:512],b['v'].reshape(p,-1))
  cache=b.get('cache');scale=float(b['rope']['scaling'])
  assert cache is not None and cache.shape[1]==64
  if not i:
   if not Path('private/rope.pt').exists():torch.save(dict(cache=cache.cpu(),scaling=scale),'private/rope.pt')
   assert torch.equal(torch.load('private/rope.pt',weights_only=True)['cache'],cache.cpu())
   instrument.install('private/rope.pt')
  else:assert torch.equal(torch.load('private/rope.pt',weights_only=True)['cache'],cache.cpu())
  assert torch.equal(pos,b['positions_at_write'])
  m=model
  en=m.norm(F.embedding(t,m.embedding),'enorm');hn=m.norm(h,'hnorm')
  z=m.fuse(t,h);x=m.norm(z,'input_layernorm')
  def kv(x):
   y,r=m.lin(x,'attention.kv_a_proj_with_mqa').split([512,64],-1)
   y=m.norm(y,'attention.kv_a_layernorm')
   ro=m.rotary(r[:,None,:],pos).view(p,2,32).transpose(1,2).reshape(p,64)
   return torch.cat([y,ro],-1)
  layers={n:diff(y,b[n]) for n,y in [('enorm',en),('hnorm',hn),('fuse',z),('layer_input',x)]}
  for name,y in [('kv',x),('kv_given_service_x',b['layer_input'])]:
   for label,s in [('latent',slice(0,512)),('rot',slice(512,None))]:
    layers[name+'_'+label]=diff(kv(y)[:,s],b['k'].reshape(p,-1)[:,s])
  orig=m.norm;features={}
  def norm(y,n):
   z1=orig(y,n)
   if n=='final_layernorm':features.update(pre_norm=y,normalized=z1)
   return z1
  m.norm=norm
  logits=m.rollout(a['ids'][:p+1],h,torch.tensor([p+1],device='cuda'),1,False)[0,0].float()
  m.norm=orig
  for n,v in features.items():layers[n]=diff(v,b[n][-1:])
  l=b['logits'][-1].float()
  layers['logits']=diff(logits,l)
  candidates=torch.load(raw/(k+'.proposal'),weights_only=True).flatten()
  assert int(candidates[0])==int(t[-1]) and int(candidates[1])==int(l.argmax())
  last=F.linear(b['normalized'][-1:],m.lm).flatten().float()
  record=dict(key=k,p=p,h_exact=True,positions_exact=True,tokens_exact=True,real_proposal_matches=True,top1_match=bool(logits.argmax()==l.argmax()),margins=[float(u.topk(2).values.diff().abs()) for u in [logits,l]],service_head=diff(last,l),layers=layers,scale=scale)
  print(record,flush=True);assert record['top1_match'];result.append(record)
 put('results/service.json',dict(probes=result,table_sha=sha('private/rope.pt')))
if __name__=='__main__':go(sys.argv[1])
