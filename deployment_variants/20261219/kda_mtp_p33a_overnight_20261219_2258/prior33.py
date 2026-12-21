from src.shared import *
import numpy as np
from collections import Counter
import sys
def auc(y,s):
 x=np.array(s);a=np.asarray(y,dtype=bool)
 _,i,c=np.unique(x,return_inverse=True,return_counts=True)
 rank=(np.cumsum(c)-(c-1)/2)[i]
 return float((rank[a].sum()-a.sum()*(a.sum()+1)/2)/a.sum()/(~a).sum())
def baseline(d,old,out):
 for name,expected in read('plans/schedule.json')['input_sha256'].items():assert sha(d/name)==expected
 totals={m:Counter() for m in ['P2','OF1','free','oracle']}
 counts=Counter();anchors={}
 for r in stream(d/'replay_branches.jsonl.gz'):
  assert r['strict']==(r['remaining']>4)
  if not r['strict']:continue
  check={b['policy']:b for b in r['branches'] if b['kind']=='check'}
  p=check['P3'];o=check['OF1'];add=o['k']==3;win=p['L']>=3
  counts.update(added=add,hit=add*win,wrong=add*(not win),miss=(not add)*win,L2_error=add*(p['L']==2))
  f=r['prefix_sha'];assert f not in anchors
  a=anchors[f]=dict(key=r['key'],pos=r['pos'],prefix_sha=f,L=p['L'],p=o['obs'],of=o['values'][0],go=add,
    check={k:{v:b[v] for v in 'N state conv target_kv draft_kv chain score_sha accepted_logits next_seed raw_hash'.split()} for k,b in check.items() if k in ['P2','P3']})
  for m in ['P2','P3','OF1']:
   b=[z for z in r['branches'] if z['kind']=='wall' and z['policy']==m]
   assert len(b)==3 and all(t['N']==check[m]['N'] for t in b)
   a[m]=dict(n=b[0]['N'],ns=sum(z['wall_ns'] for z in b)/3)
  for m,u in zip(totals,['P2','OF1','P'+str(o['k']),'P3' if win else 'P2']):totals[m].update(a[u])
 assert len(anchors)==124
 rates={m:v['n']*1e9/v['ns'] for m,v in totals.items()}
 nat=rows(d/'32K_requests.csv')
 online={}
 for k in ['P2','OF1']:
  sub=[r for r in nat if r['method']==k]
  assert len(sub)==32
  online[k]=sum(int(r['decode_n']) for r in sub)*1e9/sum(int(r['total_ns'])-int(r['ttft_ns']) for r in sub)
 a={r['key']:r for r in nat if r['method']=='OF1' and r['rep']=='1'}
 ids={r['job_id']:r for r in rows(old/'natural.csv') if r['route']=='new' and r['method']=='B03' and r['repeat']=='1' and r['key'] in a}
 assert len(a)==len(ids)==16
 of={r['key']:[dict(zip(r['columns'],t)) for t in r['data']] for r in stream(d/'32K_rounds.jsonl.gz') if r['method']=='OF1' and int(r['rep'])==1}
 points=[];common=0
 for x in stream(old/'natural_rounds.jsonl.gz'):
  if x['job'] not in ids:continue
  z=ids[x['job']];k=z['key'];seq=x['sequence']
  assert all(a[k][v]==z[v] for v in ['input_sha','output_sha','n','end','fold'])
  h={i['before']:i for i in of[k]};common+=len(set(h)&{i['before'] for i in seq})
  for t in seq[:-1]:
   u=h.get(t['before'])
   if u and u is not of[k][-1]:points.append((t['L'],u['values'][0]))
 l,p=np.array(points).T
 stats=dict(throughput=rates,natural=online,counts=counts,common=common,nonterminal=len(points),L2=int((l>=2).sum()),auc=[auc(l>=2,p),auc(l>=3,p),auc(l[l>=2]>=3,p[l>=2])])
 print(stats,flush=True)
 put(out/'prior.json',stats);put(out/'prior_anchors.json',anchors)
 assert [round(v,3) for v in [*rates.values(),*online.values()]]==[219.027,222.468,223.609,235.712,208.918,209.696]
 assert list(counts.values())==[45,28,17,19,16]
if __name__=='__main__':baseline(*map(Path,sys.argv[1:]))
