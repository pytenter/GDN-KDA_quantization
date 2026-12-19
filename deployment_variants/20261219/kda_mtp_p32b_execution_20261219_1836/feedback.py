"""Isolate historical-feature shift at identical observed current probabilities."""
from statlib import *
def explain(d,prior):
 m=index(d);bank=read(d/'short.json')
 tr={(x['key'],x['pos']):x for x in stream(prior/'trajectory.jsonl.gz') if x['band']=='32K'}
 natural={(x['key'],x['rep']):x for x in stream(d/'closed_rounds.jsonl.gz') if x['method']=='OF2'}
 n=0;records=[];mixed=[]
 for z in stream(d/'numerical_replay.jsonl.gz'):
  key=z['key'];a,b=[natural[key,j]['data'] for j in [1,2]]
  assert a==b and len(a)==len(z['data'])
  bo=bank[m[key]['fold']];assert key in bo['test']
  mo=bo['models']['F2_2'];cut=bo['cost']['32K']['q3']
  def cpu(p1,p2,h):
   obs=[p2,p1,math.log(p1)+math.log(p2),min(p1,p2),(p1+p2)/2]+h
   parts=[w*min(12.,max(-12.,(v-u)/s)) for v,w,u,s in zip(obs,mo['coef'],mo['mean'],mo['scale'],strict=True)]
   return 1/(1+math.exp(-mo['bias']-sum(parts)))
  past=[]
  for t,(pos,k,L,N,value,p1,p2,*h) in enumerate(z['data']):
   assert [pos,k,L,N]==[a[t][j] for j in (0,1,3,4)]
   obs=hist(past)
   assert max(abs(y-u) for y,u in zip(h,obs))<1e-6
   val=cpu(p1,p2,obs);delta=val-value
   assert abs(delta)<5e-5 and k==2+int(val>cut)
   r=dict(key=key,pos=pos,round=t,k=k,L=L,prob=value,cut=cut,error=abs(delta),hist8=obs[3],p2=p2,p1=p1,history3=None,swapped=None,swapped_take=None)
   if (key,pos) in tr:
    base=tr[key,pos]
    h3=[base[name] for name in hist_names]
    swap=cpu(p1,p2,h3)
    r.update(history3=h3[3],swapped=swap,swapped_take=int(swap>cut))
    mixed.append(r)
   records.append(r);past.append(dict(k=k,L=L))
 assert len(records)==sum(len(y['data']) for y in natural.values())//2
 save(d/'probability_audit.jsonl.gz',records)
 out=[]
 for typ,ys in [('all',records),('common',mixed)]:
  for subset,rs in [('overall',ys)]+list(group(ys,lambda x:x['key']).items()):
   def avg(k):return sum(x[k] for x in rs)/len(rs)
   e=dict(sample=typ,key=subset,n=len(rs),actual_add=sum(x['k']==3 for x in rs),cpu_equal=len(rs),max_error=max(x['error'] for x in rs),history8=avg('hist8'),mean_score=avg('prob'),prior_hist8=None,prior_score=None,prior_add=None)
   if typ=='common':e.update(prior_hist8=avg('history3'),prior_score=avg('swapped'),prior_add=sum(x['swapped_take'] for x in rs))
   out.append(e)
 run=read(d/'numerical_run.json')
 code=Path(__file__).resolve().parent
 assert run['exit']==0 and run['device']==read(d/'closed_environment.json')[0]['device'] and run['source']==sha(d/'hist01.sha')
 for pair in (d/'hist01.sha').read_text().splitlines():
  digest,name=pair.split()
  candidate=next(code/p/Path(name).name for p in ['history_diag','optimized','probe','src'] if (code/p/Path(name).name).exists())
  assert digest==sha(candidate)
 file=d/'T9_correctness.csv'
 old=[x for x in rows(file) if x['stage']!='hist01']
 old.append(dict(stage='hist01',check='EF2 逐轮概率、真实历史与两次在线动作',matches=len(records),denominator=len(records),remark='独立诊断，CPU 复算，计时排除'))
 write(file,old)
 write(d/'history_feedback.csv',out);print([x for x in out if x['key']=='overall'])
if __name__=='__main__':explain(Path(sys.argv[1]),Path(sys.argv[2]))
