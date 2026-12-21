"""Only the policy runs here. Native draft graph segments, target and KV are shared."""
from runner import rows,read,h,put,dest,mode
import torch
from pathlib import Path
from extheads import Head,Predictor,update,dv_step
from calibrate import GRID
RULES=('dv','specpp','svip')
def init(on):
 if mode=='collect':return
 cal=mode in ('calibration','precheck')
 on.tune=GRID if cal else read('frozen/selected.json')['selection']
 s=on.seg
 on.ent={r:s._graph(lambda:s._stats(r,r+1)) for r in range(14)}
 info=read('results/fit.json');assert info['width']==s.carry.shape[1] and s.carry.shape[0]==1
 on.head_e={};on.pred={}
 for lab,conf in on.tune.items():
  if not lab.startswith('specpp'):continue
  D=conf['D']
  if D not in on.head_e:
   f=Path('frozen')/(('fold' if cal else 'all')+str(D)+'.pt')
   digest=h(f.read_bytes())
   assert digest==info['sha'][f.name] and (cal or conf['sha']==digest)
   mod=Head(D,info['width']);mod.load_state_dict(torch.load(f,weights_only=True,map_location='cpu'))
   on.head_e[D]=mod.cuda().eval().requires_grad_(False)
  on.pred[lab]=Predictor(on.head_e[D],conf['h'],s.carry,s._graph)
 on.dv=(.6,None)
 on.audit=False
 on.label=None
 put(dest/'policies.json',dict(config=on.tune,entropy_graphs=len(on.ent),width=info['width']))
def run(on):
 code=on.code;s=on.seg
 lab=on.label if on.label in on.tune and on.label.split('_')[0]==code else code
 cfg=on.tune[lab];audit=on.audit
 if audit:on.debug=[]
 if code=='specpp':
  head=on.pred[lab];head.acc.fill_(1.)
  s.stage(1,2)
 for m in range(2 if code=='specpp' else 1,15):
  if code=='dv':
   s.p_only[m-1].replay()
   obs=s.values[0,m-1,0].item()
   a=dv_step(obs,on.dv[0],m)
  elif code=='svip':
   on.ent[m-1].replay()
   obs=s.values[0,m-1,4].item()
   a=m if obs>cfg['H'] else (15 if m==14 else -1)
  else:
   assert code=='specpp'
   head.graph.replay()
   obs=head.stop.item()
   a=m if obs else (15 if m==14 else -1)
   if audit:on.debug.append((m,s.carry.clone(),head.acc.item(),head.prob.item()))
  on.cur['actions'].append([m,obs,a])
  if a>0:
   if a>m:s.stage(m,a)
   return a
  s.stage(m,m+1)
 raise AssertionError
def feedback(on,rid,L,k):
 label=rid.split(':')[2]
 if label.split('_')[0]=='dv':
  assert on.label==label
  on.dv=update(on.dv,L,k,on.tune[label]['alpha'])
def audit(on,code,row):
 """Independent CPU scores. Copies only for untimed probes."""
 import numpy as np
 from copy import deepcopy
 s=on.seg;k=row['k']
 obs=row['actions'];p=s.logits[:k].float().cpu()
 assert torch.isfinite(p).all()
 # Long-vocabulary CPU FP32 reduction can lose many low-mass terms.
 # Keep it in the audit, check against independent FP64 and CUDA FP32.
 z=p.double().log_softmax(-1);prec=z.exp()
 maxima=prec.amax(-1).numpy()
 ent=-(prec*z).sum(-1).numpy()
 v=s.logits[:k].float()
 logp=v.log_softmax(-1)
 gpu_p=v.softmax(-1).amax(-1).cpu().numpy()
 gpu_e=-(logp*logp.exp()).sum(-1).cpu().numpy()
 cpu_p=p.softmax(-1).amax(-1).numpy()
 row.update(cpu32_p64=float(abs(cpu_p-maxima).max()),gpu32_p64=float(abs(gpu_p-maxima).max()),gpu32_e64=float(abs(gpu_e-ent).max()))
 assert row['gpu32_p64']<1e-5 and row['gpu32_e64']<2e-5,row
 assert torch.equal(s.tokens.flatten()[:k].cpu(),p.argmax(-1))
 assert torch.equal(on.c['seed_audit'].flatten().cpu(),p[0])
 ex=[];err=0.;acc=1.
 cfg=on.tune.get(code,on.tune.get(on.label))
 if code=='specpp':
  mod=deepcopy(on.head_e[cfg['D']]).cpu()
  assert len(on.debug)==len(obs)
 for i,(m,q,a) in enumerate(obs):
  assert m==i+1+(code=='specpp')
  if code=='C':
   pars=on.models[on.meta[on.train_key]['fold']]
   z=pars['heads'][str(m)]
   x=((maxima[:m]-z['mean'])/z['std']).clip(-12,12)
   pred=np.minimum.accumulate(1./(1.+np.exp(-(x@z['w']+z['b']))))
   charge=np.asarray(pars['cost'][{'speed8':'8K','speed32':'32K'}[on.meta[on.train_key]['group']]]['charge'])
   best=int((1+np.cumsum(pred)-charge)[m-1:].argmax())+m
   assert best==q
   err=max(err,float(np.max(abs(maxima[:m]-s.values[0,:m,0].cpu().numpy()))))
   expected=max(m+1,best) if best<=m+1 else -1
  elif code=='specpp':
   j,h,actual,prob=on.debug[i];assert j==m
   pp=mod(h.detach().cpu()).softmax(-1)[0,1].item()
   acc=float(np.float32(acc*pp))
   err=max(err,abs(prob-pp),abs(acc-actual))
   assert bool(1-acc>cfg['h'])==q
   expected=m if q else (15 if m==14 else -1)
  else:
   u=float(maxima[m-1] if code=='dv' else ent[m-1])
   err=max(err,abs(u-q),abs(q-float(gpu_p[m-1] if code=='dv' else gpu_e[m-1])))
   fire=u<on.dv[0] if code=='dv' else u>cfg['H']
   expected=m if fire else (15 if m==14 else -1)
  assert expected==a
  ex.append(expected)
 assert ex[-1]==k and all(x==-1 for x in ex[:-1]) and err<2e-5,(err,code)
 row.update(cpu_action_checks=len(ex),max_delta=err,seed_logit_ok=True)
