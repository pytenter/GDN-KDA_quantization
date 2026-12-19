"""Post hoc paired events. Never called by the controller or between requests."""
from src.shared import rows,stream,write,read
from pathlib import Path
from collections import Counter,defaultdict
import sys
import numpy as np
def online(d,name):
 req={int(r['seq']):r for r in rows(d/(name+'_requests.csv'))}
 ids={};trajectories=defaultdict(dict)
 for doc in stream(d/(name+'_rounds.jsonl.gz')):
  k=doc['key'];x=req[doc['seq']]
  identity=(x['input_sha'],x['output_sha'],x['n'],x['end'])
  assert ids.setdefault(k,identity)==identity
  trajectories[k][doc['rep'],doc['method']]={v[0]:v for v in doc['data']}
 # Compare delivered counts at common logical starts. Each run used its own actual proposals.
 hist=Counter();ident=Counter()
 for key,byarm in trajectories.items():
  for m in ['P2','DF0','OF1','Joint']:
   if byarm[1,m]==byarm[2,m]:ident[m]+=1
  j=byarm[1,'Joint']
  for m in ('P2','DF0','OF1'):
   u=byarm[1,m]
   for p in j.keys()&u.keys():
    hist[m,j[p][1],u[p][1],j[p][4]-u[p][4]]+=1
 decisions=[dict(control=h[0],joint_k=h[1],other_k=h[2],delta_N=h[3],unique_in_first_rep=v) for h,v in sorted(hist.items())]
 write(d/(name+'_common_summary.csv'),decisions)
 write(d/(name+'_repeat_check.csv'),[dict(method=m,exact_round_traces=ident[m],total=len(trajectories)) for m in ('P2','DF0','OF1','Joint')])
 summary=[]
 for k in sorted(trajectories):
  cases=trajectories[k]
  for rep in (1,2):
   j=cases[rep,'Joint']
   for m in ('P2','DF0','OF1'):
    other=cases[rep,m]
    shared=sorted(j.keys()&other.keys())
    c=Counter()
    for p in shared:
     _,depth,w,l,n,*_=j[p];a=other[p]
     if m=='DF0':assert j[p][8][0]==a[8][0]
     if m=='OF1' and depth>1:assert j[p][8][1]==a[8][0]
     if depth==a[1]:assert j[p][2:5]==a[2:5]
     if depth==1:c['early']+=1;c['early_lost']+=a[4]-n
     if depth==3:c['third']+=1;c['third_added']+=n-a[4]
    summary.append(dict(key=k,rep=rep,control=m,starts=len(j),shared=len(shared),shared_early=c['early'],lost=c['early_lost'],shared_third=c['third'],added=c['third_added'],joint_k1=sum(v[1]==1 for v in j.values()),joint_k3=sum(v[1]==3 for v in j.values()),accepted_three=sum(v[3]==3 for v in j.values()),third_delivered4=sum(v[4]==4 for v in j.values()),repeat_identical=int(j==cases[3-rep,'Joint'])))
 write(d/(name+'_common_starts.csv'),summary)
 # The difference of differences is computed on time per delivered token.
 keys=sorted(trajectories);q={r['key']:r['entropy'] for r in req.values()}
 rng=np.random.default_rng(321219)
 weights=np.empty((10000,16))
 for e in ('high','low'):
  ids=[i for i,k in enumerate(keys) if q[k]==e];assert len(ids)==8
  weights[:,ids]=rng.multinomial(8,[.125]*8,size=10000)
 metrics={}
 for m in ['P2','DF0','OF1','Joint']:
  selected=[r for r in req.values() if r['method']==m]
  mat=np.array([[sum(int(r[f]) for r in selected if r['key']==k) for f in ['decode_ns','decode_n','rounds']] for k in keys],dtype=float)
  a,b,c=np.vstack([mat.sum(0),weights@mat]).T
  metrics[m]=(a/b/1000,b/c,a/c/1e6)
 changes=[]
 for metric,i in [('us_per_delivered',0),('delivered_per_round',1),('ms_per_round',2)]:
  v=metrics['Joint'][i]-metrics['DF0'][i]-metrics['OF1'][i]+metrics['P2'][i]
  lo,hi=np.quantile(v[1:],[.025,.975])
  changes.append(dict(metric=metric,interaction=v[0],low=lo,high=hi))
 write(d/(name+'_interactions.csv'),changes)
 agg={}
 for t in req.values():
  r=agg.setdefault(t['method'],Counter());r.update(ns=int(t['decode_ns']),R=int(t['rounds']),N=int(t['decode_n']))
 costs=[]
 for u,v in [('Joint','P2'),('Joint','DF0'),('Joint','OF1'),('DF0','P2'),('OF1','P2')]:
  a,b=agg[u],agg[v]
  assert a['N']==b['N']
  mt=a['ns']/a['R'];base=b['ns']/b['R']
  costs.append(dict(candidate=u,control=v,delivered=a['N'],delta_rounds=a['R']-b['R'],relative_ms_pct=100*(mt/base-1),relative_delivery_pct=100*(b['R']/a['R']-1),saved_us_round=(base-mt)/1e3,required_saving_us=(1-b['R']/a['R'])*base/1e3,saved_at_control_rounds_ms=(base-mt)*b['R']/1e6,added_rounds_ms=mt*(a['R']-b['R'])/1e6,net_extra_ms=(a['ns']-b['ns'])/1e6))
 write(d/(name+'_time_decomposition.csv'),costs)
if __name__=='__main__':
 d=Path(sys.argv[1])
 for n in ['32K','8K']:
  if (d/(n+'_rounds.jsonl.gz')).exists():online(d,n)
