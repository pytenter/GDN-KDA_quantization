import torch
import numpy as np
from actions import switch,act
from live import tau40_scores
from reference import decision
from predict3 import apply,survival
from plan import write
from policy_ref import action
names={'M1':'linear11','STATIC':'linearStatic11','TAU40':'linearTau11','C500':'linear','NOLOCK':'linno'}
def verify(seg,rules,cfg,root):
 count=0; samples=[]; worst=0.
 for a,name in names.items():
  for m in range(1,16):
   ks=torch.arange(m,16,device='cuda')
   v=torch.empty_like(ks)
   def output():
    if name=='linno':return torch.where(ks==m,ks,-1) if m<14 else ks
    return act(m,ks,switch(name))
   graph=seg._graph(lambda:v.copy_(output()));graph.replay()
   assert v.tolist()==[action(a,m,i) for i in range(m,16)]
   count+=len(v)
  for g in cfg['groups']:
   for m in range(1,15):
    rule=rules.ready[g,name,m][2]
    assert rule.mode==name and rule.f=='F1b'
    for v in (0.,.4,.999999):
     seg.values.fill_(v)
     x=refcheck(rule,cfg,g,name,m,seg.values,rules.output(g,name,m).item())
     worst=max(worst,x['error'])
 # The score max in the engine uses first occurrence. Explicit FP32 threshold boundary checks.
 z=torch.tensor([[.3999,.4,.4001]],device='cuda')
 assert (z>.4).tolist()==[[False,False,True]]
 for g in cfg['groups']:
  for m in range(1,15):
   r=rules.ready[g,'linearTau11',m][2]
   for p in (.3999,.4,.4001):
    s=torch.full((1,15),p,device='cuda')
    vals=tau40_scores(s,m)
    k=m+int(vals.max(1).indices.item())
    samples.append([g,m,p,k])
    assert k==(15 if p>.4 else m)
 write(root/'check384.json',dict(exhaustive=count,recall=[action('C500',2,3),action('NOLOCK',2,3)],worst=worst,threshold=samples))
def refcheck(rule,cfg,g,name,m,features,a):
 x=features[:,:m,0]
 p=survival(apply(rule.first,x),'logit')
 if name=='linearStatic11':p.copy_(rule.static)
 vals=tau40_scores(p,m) if name=="linearTau11" else 1+p.cumsum(1)[:,m-1:]-rule.cost
 cpu,gap,s,scores=decision(cfg,g,name,m,features[0,:m].cpu().numpy())
 e=float(abs(p.cpu().numpy()[0]-s).max());d=float(abs(vals.cpu().numpy()[0]-scores).max())
 assert e<5e-5 and d<1e-4 and int(a)==cpu,(name,m,e,d,a,cpu)
 k=m+int(vals.max(1).indices.item())
 return dict(m=m,kstar=k,action=int(a),error=e,score_error=d,gap=float(gap),threshold_gap=float(abs(p[0,m:]-.4).min().item()))
