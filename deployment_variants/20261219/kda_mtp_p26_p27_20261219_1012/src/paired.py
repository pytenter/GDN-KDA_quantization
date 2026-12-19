"""Frozen trial logic. All candidates start from the old trajectory, with restored caches."""
from runner import mode,read
from split_plan import rot
import torch,statistics
LIMIT=read('frozen/protocol.json')['limits']
S=[0,8,16,32]
def compare(ref,row):
 for k in ('score_sha','target','ties','chain','emitted','n','state','target_kv','draft_kv'):
  assert ref[k]==row[k],(k,row['k'],row['s'])
 m=row['mla'];b=ref['mla']
 for k in ('query','slots','kv','prefix','physical','scale'):assert b[k]==m[k],(k,row)
 for n in ('max_abs','rel_l2'):assert m[n]<=max(LIMIT[n],2*b[n]),(n,m,b)
 assert m.get('lse_abs',0)<=LIMIT['lse_abs'],m
 row['next_equal']=int(row['next_top1']==ref['next_top1'])
def study(run,c,z,first):
 seed=z['turn']+sum(z['key'].encode())
 for k in (range(1,16) if mode=='cross' else range(1,6)):
  baseline=run(k,0,'check',1)
  chain=c['proposed'].clone()
  # On restored branches the proposal kernels and starting seed must match.
  for s in S[1:]:
   row=run(k,s,'check',1)
   compare(baseline,row)
  if mode=='cross':
   if k!=15:continue
   greedy=chain.flatten().clone()
   for j in range(1,k+1):
    greedy[j]=baseline['target'][j-1]
    baseline=run(k,0,'check',10+j,greedy)
   assert baseline['n']==16
   for s in S[1:]:compare(baseline,run(k,s,'check',25,greedy))
   for j in [1,7,15]:
    bad=greedy.clone();bad[j]=(bad[j]+1)%150000
    ref=run(k,0,'check',25+j,bad);assert ref['n']==j
    changed=bad.clone();changed[j+1:]=(bad[j+1:]+17)%150000
    after=run(k,0,'check',45+j,changed)
    for s in S[1:]:
     a=run(k,s,'check',25+j,bad);compare(ref,a)
     b=run(k,s,'check',45+j,changed);compare(after,b)
     for name in ('n','state','emitted','target_kv','draft_kv','next_logits'):
      assert a[name]==b[name],(name,s,j)
   continue
  # Native verified proposal has just been checked equal for all split counts.
  # Recompute it on each replay. No injection, synchronizing callbacks or copies.
  for rep in range(-2,22 if k==3 else 4):
   if rep==0:continue
   for t in (['wall','event'] if rep%2 else ['event','wall']):
    order=rot(S,seed+rep)
    if rep%8>=4:order=order[::-1]
    for i,s in enumerate(order):
     x=run(k,s,t,rep)
     assert (x['emitted'],x['n'],x['next_top1'])==(baseline['emitted'],baseline['n'],next(a['next_top1'] for a in z['rows'] if a['k']==k and a['s']==s and a['kind']=='check' and a['rep']==1))
     x.update(timed=rep>0,order=i)
