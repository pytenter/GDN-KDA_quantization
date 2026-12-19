"""Independent decision replay on all unique P2.7 strict prefixes.
The hindsight actions here are never provided to online workers.
"""
import csv,json,sys,hashlib
import numpy as np
from pathlib import Path
from report import read,save,js
def run(d,base):
 cfg=js(d/'models.json')
 for name,sha in js(d/'training.json')['source'].items():
  assert hashlib.sha256((base/name).read_bytes()).hexdigest()==sha
 def ix(r):return r['key'],int(r['anchor'])
 allrows=[r for r in read(base/'features.csv') if r['strict']=='1']
 X={};info={}
 for r in allrows:
  i=ix(r);info[i]=r
  X.setdefault(i,{})[int(r['m'])]=float(r['max_probability'])
 N={};T={}
 for r in read(base/'strict_branches.csv'):
  i=ix(r);k=int(r['k']);N.setdefault(i,{})[k]=int(r['N'])
  T.setdefault(i,{}).setdefault(k,[]).append(int(r['wall_ns'])*1e-9)
 actions={(ix(r),r['method']):r for r in read(d/'oof_actions.csv')}
 assert len(actions)==461*4
 output=[];totals=[];short=[];fitcheck=[]
 for band in ('8K','32K'):
  ids=sorted(i for i in X if info[i]['cell'].startswith(band))
  n=np.array([[N[i][j] for j in range(1,16)] for i in ids])
  t=np.array([[np.mean(T[i][j]) for j in range(1,16)] for i in ids])
  idx=np.arange(len(ids));constant=np.ones(len(ids),int)
  def rate(k):return n[idx,k].sum()/t[idx,k].sum()
  def oracle(maximum):
   rho=rate(constant)
   for _ in range(80):
    k=(n[:,:maximum]-rho*t[:,:maximum]).argmax(1)
    if abs(rate(k)-rho)<1e-9:return k
    rho=rate(k)
   raise ValueError
  pred=[];charges=[];first=[];rho=[];meas=[]
  for i in ids:
   f=str(info[i]['fold']);q=cfg[f]
   assert i[0] in q['test'] and i[0] not in q['train']+q.get('external',[])
   xf=np.array([X[i][m] for m in range(1,16)],'f')
   qh=[]
   for m in range(1,15):
    h={k:np.array(v,'f') for k,v in q['heads'][str(m)].items()}
    y=np.clip((xf[:m]-h['mean'])/h['std'],-12,12)@h['w']+h['b']
    qh.append(np.minimum.accumulate(1/(1+np.exp(-np.clip(y,-40,40)))))
   pred.append(qh);charges.append(q['cost'][band]['charge']);rho.append(q['cost'][band]['rho'])
   first.append(qh[0][1])
  pred=np.array(pred);charges=np.array(charges);rho=np.array(rho)
  for f in '0123':
   a=np.array([info[i]['fold']!=f for i in ids])
   costs=t[a].mean(0);speed=n[a].sum(0)/t[a].sum(0)
   model=cfg[f]['cost'][band]
   assert np.isclose(speed.max(),model['rho'])
   assert np.allclose(np.polyval(np.polyfit(np.arange(15),costs,1),np.arange(15)),model['seconds'])
   for j in range(15):
    fitcheck.append(dict(band=band,fold=f,k=j+1,measured_ms=costs[j]*1e3,fitted_ms=model['seconds'][j]*1e3,ref_tok_s=speed[j]))
  ref=rate(constant)
  for maximum in (4,15):
   best=oracle(maximum)
   # Perfect-label diagnostic, but prices and linear costs remain frozen training-fold values.
   perfect=(n[:,:maximum]-charges[:,:maximum]).argmax(1)
   for method in ('EF' if maximum==4 else 'CD'):
    ks=[]
    for a,i in enumerate(ids):
     for m in range(1,maximum):
      value=1+pred[a,m-1].cumsum()-charges[a]
      j=int(np.argmax(value[m-1:maximum]))+m
      if j<=m+1:
       choose=j+int(j==m and (m>1 or method in 'CE'))
       break
     obs=actions[i,method]
     assert choose==int(obs['k']) and int(obs['checks'])==m and int(obs['N'])==n[a,choose-1]
     ks.append(choose-1)
     output.append(dict(band=band,key=i[0],anchor=i[1],method=method,k=choose,oracle_k=best[a]+1,L15=n[a,-1]-1,N=n[a,choose-1],N2=n[a,1],chosen_ms=t[a,choose-1]*1000,fixed2_ms=t[a,1]*1000,oracle_N=n[a,best[a]],oracle_ms=t[a,best[a]]*1000,p2_first=first[a],p3_first=pred[a,0,2]))
    k=np.array(ks);bad=(k>=4)&(best<4)
    def pct(v):return 100*(rate(v)/ref-1)
    totals.append(dict(band=band,method=method,starts=len(k),prompts=len(set(i[0] for i in ids)),fixed2=ref,choice=rate(k),gain_pct=pct(k),oracle=rate(best),oracle_pct=pct(best),perfect_accept_C5_pct=pct(perfect),chosen1=int(sum(k==0)),optimal1=int(sum(best==0)),hit1=int(sum((k==0)&(best==0))),chosen34=int(sum((k>=2)&(k<=3))),optimal34=int(sum((best>=2)&(best<=3))),hit34=int(sum((best>=2)&(best<=3)&(k>=2)&(k<=3))),wrong5plus=int(sum(bad)),excess5_ms=float((t[idx,k]-t[idx,best])[bad].sum()*1000),budget_us=1e6*(n[idx,k].sum()/ref-t[idx,k].sum())/len(k)))
    short.append(dict(band=band,method=method,first_stop=int(sum(k==0)),failed_second=int(sum(n[:,1]<3)),caught_second_failure=int(sum((n[:,1]<3)&(k==0))),lost_second=int(sum((n[:,1]==3)&(k==0))),extra_accepted_3=int(sum(n[:,2]==4)),extra_accepted_4=int(sum(n[:,3]==5)),selected3_correct=int(sum((k>=2)&(n[:,2]==4))),selected4_correct=int(sum((k>=3)&(n[:,3]==5)))))
 save(d/'prefix_diagnosis.csv',totals);save(d/'short_long.csv',short)
 save(d/'prefix_pairs.csv',output);save(d/'cost_fit.csv',fitcheck)
 print('strict decisions recomputed',len(output))
if __name__=='__main__':run(*map(Path,sys.argv[1:3]))
