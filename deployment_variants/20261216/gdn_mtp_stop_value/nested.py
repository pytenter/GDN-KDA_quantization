"""Generate stop events using exclusively allowed prompts. No outer OOF stacking."""
from common import *
import frozen as v
from frozen import torch
ledger=[]
for g in glist:
 F='F1' if g=='speed8' else 'F12'; spec=books[g,0]
 features=[v.features(v.tensor(X[:,:j]),None,F,None) for j in range(1,15)]
 y=v.tensor(L[:,None]>=np.arange(1,16))
 def train(base,ids,name):
  assert not set(K[base])&set(K[ids])
  pred=np.zeros((len(ids),14,15),'f');heads=[]
  for j,x in enumerate(features):
   h=v.trained(x[base],y[base],'logit',446,None)
   pred[:,j]=v.survival(v.apply(v.bind(h,'cpu'),x[ids]),'logit').numpy()
   heads.append(h)
  dump(R/'models'/f'heads-{g}-{name}.json',heads)
  return pred
 preds={}
 for count in (1,2):
  for bit in range(1,15):
   if bit.bit_count()!=count:continue
   allowed=V3&masked(bit)
   ids=np.where(~masked(bit)&(G==g))[0]
   p=np.zeros((size,14,15),'f');p[ids]=train(allowed,ids,str(bit))
   preds[bit]=p
   print('head',g,bit,allowed.sum(),flush=True)
 for bit in range(1,15):
  allowed=V3&masked(bit);idx=ii[(~masked(bit))&(G==g)]
  tr=ii[allowed&(G==g)]
  if bit.bit_count()==3:
   f=next(f for f in range(4) if not bit&one(f))
   s=books[g,f];p=B['P'][idx]
   assert np.allclose(s['cost'],t[tr].mean(0),rtol=0,atol=1e-12)
  else:
   inner=np.zeros((size,14,15),'f')
   if bit.bit_count()==1:
    part=v.folds(K[allowed],2,'sv-nested')
    for h in (0,1):
     tr0=ii[allowed][part!=h];z=ii[allowed][part==h];z=z[G[z]==g]
     inner[z]=train(tr0,z,f'{bit}-{h}')
   else:
    for f in set(cv[tr]):
     z=tr[cv[tr]==f];inner[z]=preds[bit^one(int(f))][z]
   assert np.all(inner[tr,0,0]>0)
   prices=dict(cost=t[tr].mean(0).tolist(),rho=float((n[tr].sum(0)/t[tr].sum(0)).max()),fee=spec['fee'],delta=spec['delta'])
   s=v.fit3(v.take(A,inner,tr),prices,spec['model'],spec['kind'],[1,2]);p=preds[bit][idx]
  assert not set(K[allowed])&set(K[idx])
  acts={k:np.zeros((len(idx),15),int) for k in ('action','static','early','forced','best')}
  gain=np.zeros((len(idx),15,2));value=np.zeros((len(idx),15,2))
  for j in range(1,15):
   pp=v.tensor(p[:,j-1]);b=v.entry(s,j)
   k,u,e,gap=v.score(pp,b)
   acts['best'][:,j]=k.numpy();value[:,j]=np.stack((u.numpy(),gap.numpy()),1)
   a=len(b['options'])
   if a:
    z=v.apply(b['value'],v.design(pp,j,u,e,gap))
    if s['kind']=='D4':z=z[:,:a]-s['guard']*z[:,a:].clamp_min(0).sqrt()
    gain[:,j,:a]=z.numpy()
   for var,mode in [('action','free'),('static','static'),('early','noearly'),('forced','one')]:
    opt=dict(s,restrict=mode,schedule=([1,3,6,10,14] if g=='speed32' and mode=='static' else list(range(1,15))))
    acts[var][:,j]=v.policy(pp,j,opt,b).numpy()
  if bit.bit_count()==3:
   for k,a in acts.items():assert np.array_equal(a,B[k][idx]),(g,k,np.sum(a!=B[k][idx]))
  result=dict(index=idx,act=acts['action'])
  for name in ('action','early','forced','static'):
   m,start,charge,calls=path(acts[name],s)
   result.update({name+term:x for term,x in zip(('k','start','cost','calls'),(m,start,charge,calls))})
  m=result['actionk'];start=result['actionstart'];I=np.arange(len(idx));j=m.clip(max=14)
  result.update(p=p[I,j-1],gains=gain[I,j],value=value[I,j],lockgain=gain[I,start],best=acts['best'][I,j])
  np.savez_compressed(R/f'stops-{g}-{bit}.npz',**result)
  dump(R/'models'/f'rules-{g}-{bit}.json',s)
  ledger.append(dict(group=g,mask=bit,fit_folds=','.join(map(str,sorted(set(cv[tr])))),n_tr=len(tr),n_ev=len(idx),overlap=0,train_ids=' '.join(sorted(set(A['prompt_id'][allowed]))),test_ids=' '.join(sorted(set(A['prompt_id'][idx])))))
  print('base fit',g,bit,len(idx),flush=True)
write(R/'isolation.csv',ledger)
