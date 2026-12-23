"""GPU qualification only. Never instrument formal rounds."""
import torch,numpy as np
from actions import act,switch
from live import marginal,tau40_scores
from reference import decision
from predict3 import apply,survival
from policy_reference import step,A_TAU
from plan import write
import os
N={'linear11':'A','linearTau11':'B','linearStatic11':'STATIC40','linear':'NOEXT40','linno':'NOLOCK40'}
def refcheck(rule,cfg,g,name,m,features,a):
 p=survival(apply(rule.first,features[:,:m,0]),'logit')
 if name=='linearStatic11':p.copy_(rule.static)
 vals=marginal(p,m,rule.price)
 cpu,gap,s,scores=decision(cfg,g,name,m,features[0,:m].cpu().numpy())
 e=float(abs(p.cpu().numpy()[0]-s).max());d=float(abs(vals.cpu().numpy()[0]-scores).max())
 assert e<5e-5 and d<1e-4 and int(a)==cpu,(name,m,e,d,a,cpu)
 k=m+int(vals.max(1).indices.item())
 name0=N[name]
 kk,kind,n=step(name0,'8K' if g=='speed8' else '32K',m,p[0].cpu().numpy(),rule.q.get('static'))
 assert kk==k and int(a)==(-1 if kind=='recheck' else n)
 old=(tau40_scores(p,m) if name=='linearTau11' else (1+p.cumsum(1)[:,m-1:]-rule.cost))
 k0=m+int(old.max(1).indices.item())
 return dict(m=m,kstar=k,action=int(a),kind=kind,error=e,score_error=d,gap=float(gap),legacy_k=k0,threshold_gap=float(abs(p[0,m:]-rule.price).min().item()))
def verify(seg,rules,cfg,root):
 t0=seg.graphs_created
 rng=np.random.default_rng(446);out=[];worst=0;total=0
 for g in ('speed8','speed32'):
  ctx='8K' if g=='speed8' else '32K'
  for name in cfg['methods'][g]:
   arm=N[name];tau=np.float32(A_TAU[ctx] if arm=='A' else .4)
   seq=np.array([np.full(15,x,np.float32) for x in [tau,np.nextafter(tau,np.float32(0)),np.nextafter(tau,np.float32(1)),tau-1e-4,tau+1e-4]],np.float32)
   seq=np.vstack([seq,np.sort(rng.random((48,15),dtype=np.float32),axis=1)[:,::-1],(np.arange(15)[None,:]<np.arange(16)[:,None]).astype(np.float32)])
   static=cfg['live'][g][name].get('static')
   same=np.asarray([static]*len(seq),np.float32) if arm=='STATIC40' else seq
   signals=torch.as_tensor(same,device='cuda')
   old_changes=[];matrix=[];parity_margin=0;only=0
   for m in range(1,16):
    if m<15:
     rule=rules.ready[g,name,m][2]
     assert rule.mode==name and rule.f=='F1b' and rule.price.dtype==torch.float32 and rule.price.ndim==0 and rule.price.item()==float(tau)
     for v in (0.,.4,.999999):
      seg.values.fill_(v)
      code=int(rules.output(g,name,m).item())
      x=refcheck(rule,cfg,g,name,m,seg.values,m+1 if code>15 else code);worst=max(worst,x['error'])
      assert (code>15)==(name.endswith('11') and x['kstar']==m)
     price=rule.price
    ks=torch.empty(len(seq),dtype=torch.long,device='cuda');ans=torch.empty_like(ks)
    def run():
     if m==15:
      ks.fill_(15);ans.fill_(15);return
     ks.copy_(m+marginal(signals,m,price).max(1).indices)
     if name=='linno':ans.copy_(torch.where(ks==m,ks,-1) if m<14 else ks)
     else:ans.copy_(act(m,ks,switch(name)))
    gr=seg._graph(run);gr.replay()
    kg=ks.tolist();ag=ans.tolist()
    if arm in ('A','B') and m<15:
     previous=(tau40_scores(signals,m) if arm=='B' else 1+signals.cumsum(1)[:,m-1:]-rule.cost)
     ko=(m+previous.max(1).indices).tolist()
    mat=[]
    for i,p in enumerate(seq):
     k,z,j=step(arm,ctx,m,p,static)
     want=j if z!='recheck' else -1
     assert (kg[i],ag[i])==(k,want),(arm,g,m,i,kg[i],ag[i],k,want)
     if arm=='B':assert (k,z,j)==step('FULL40',ctx,m,p,static)
     if arm in ('A','B') and m<15 and ko[i]!=k:
      assert arm=='A' and min(abs(p[m:]-tau))<1e-5
      old_changes.append([m,i,ko[i],k])
      aold=m+1 if ko[i]<=m+1 else -1
      only+=int(aold!=want)
     mat.append((k,z,j));total+=1
    matrix.append(mat)
   end=[]
   for i in range(len(seq)):
    for m in range(15):
     k,z,j=matrix[m][i];v=j if z!='recheck' else -1
     if v>0:
      end.append([j,int(z=='lock')]);break
   if arm=='STATIC40':assert all(k==5 for k,z in end)
   out.append(dict(band=g,arm=arm,tau=float(tau),all_cases=len(seq)*15,comparisons=len(seq)*14,legacy_k_diff=len(old_changes),legacy_action_diff=only,first_old_difference=old_changes[:1],final_depth_and_locks=end))
 write(root/'p12_checks.json',dict(comparisons=total,worst=worst,rows=out,added_graphs=seg.graphs_created-t0))
