from src.shared import read,rows,stream,write,put,sha
from pathlib import Path
from collections import Counter,defaultdict
import sys
def run(b,d):
 data=defaultdict(dict)
 for t in rows(b/'replay_prefix.csv'):
  if t['method'] not in ('DF0','OF1','P1'):continue
  f=data[t['prefix_sha']];assert t['method'] not in f
  f[t['method']]=t
 plans=[]
 for p,f in data.items():
  a,u,c=f['DF0'],f['OF1'],f['P1']
  assert len({(t['key'],t['turn'],t['pos']) for t in f.values()})==1
  assert int(c['k'])==1 and int(a['k']) in (1,2) and int(u['k']) in (2,3)
  j=c if a['k']=='1' else u
  plans.append(dict(prefix_sha=p,key=j['key'],pos=int(j['pos']),df0=int(a['k']),of1=int(u['k']),joint=int(j['k']),N=int(j['N'])))
 counts=Counter(r['joint'] for r in plans)
 assert counts=={1:7,2:72,3:45}
 write(d/'prior_actions.csv',plans)
 q={int(x['seq']):x for x in rows(b/'closed_requests.csv')}
 assert len(q)==128
 rates=defaultdict(Counter);seen=set()
 for r in stream(b/'closed_rounds.jsonl.gz'):
  i=r['seq'];x=q[i];m=r['method'];assert i not in seen;seen.add(i)
  assert (x['method'],x['key'],int(x['rep']))==(m,r['key'],r['rep'])
  pos=1
  for before,k,w,l,n,dr,fold,split,ac in r['data']:
   assert before==pos and w==k+1 and split==16 and dr==fold==1 and 1<=n<=l+1<=w
   if m=='P2':assert k==2 and not ac
   else:
    v=1 if m=='DF0' else 2
    assert ac==[[v,k-v,k]] and k in (v,v+1)
   pos+=n
  assert int(x['rounds'])==len(r['data']) and pos==int(x['n'])==int(x['decode_n'])+1 and int(x['a1_equal'])
  ns=int(x['total_ns'])-int(x['ttft_ns']);assert ns==int(x['decode_ns'])
  rates[m].update(N=pos-1,ns=ns,rounds=len(r['data']),requests=1)
 assert seen==set(q)
 rates={m:dict(t,tps=1e9*t['N']/t['ns']) for m,t in rates.items() if m in ('DF0','OF1','P2')}
 assert [round(rates[m]['tps'],3) for m in ('P2','DF0','OF1')]==[207.603,209.940,209.944]
 doc=dict(parent='032219bde3e1821b3f745ff4a383ceefd4823f65',strict=len(plans),expected=counts,online=rates,sources={p:sha(b/p) for p in ['closed_requests.csv','closed_rounds.jsonl.gz','replay_prefix.csv','short.json','inputs.csv','anchors.json','finalo01.sha']})
 put(d/'prior.json',doc);print(counts,rates)
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
