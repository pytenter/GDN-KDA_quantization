"""Separate CPU audit of redacted records. No dependency on the analysis or engine code."""
from pathlib import Path
from collections import Counter,defaultdict
import csv,gzip,sys,json,math
import numpy as np
root=Path(sys.argv[1])
def table(name):
 with open(root/(name+'.csv')) as f:return list(csv.DictReader(f))
def load(name):return json.loads((root/(name+'.json')).read_bytes())
def ck(v,w):
 assert math.isclose(float(v),float(w),abs_tol=1e-9,rel_tol=1e-11),(v,w)
r=table('requests');p=table('panel');meta=table('inputs');train=table('extra_inputs')
assert len(r)==len(p)==1792 and len(train)==len(meta)==128
for k in ('key','prompt_id','text_sha256','ling_sha256'):assert len(set(t[k] for t in meta+train))==256
assert len(set(t['norm_sha'] for t in meta))==128
models=load('models')
old=0;delta=0
for t in meta:
 model=models[t['fold']]
 assert t['key'] not in model['external']+model['train']
 if t['source']=='prior32':
  old+=1;delta+=t['gdn_fold']!=t['fold']
  assert t['key'] in model['test']
 else:assert all(t['key'] not in m['train']+m['test'] for m in models.values())
assert old==32 and delta==10
rr={x['id']:x for x in r}
assert len(rr)==len(set(x['receipt_id'] for x in r))==1792
samples={x['key']:x for x in meta}
summary=Counter()
folds=Counter((t['fold'],t['group'],t['entropy'],t['source']) for t in meta)
assert len(folds)==32 and all(n==(6 if k[3]=='added96' else 2) for k,n in folds.items())
by=defaultdict(list)
for job in p:
 x=rr[job['id']]; assert all(x[a]==job[a] for a in job)
 key=x['key'];a=x['method'];u=samples[key]
 assert x['input_sha']==u['ling_sha256'] and x['input_len']==u['ling_tokens']
 assert int(x['first_n'])+int(x['decode_n'])==int(x['n'])<=4096
 assert int(x['decode_ns'])+int(x['ttft_ns'])==int(x['total_ns'])
 assert x['N']==x['decode_n']
 assert x['method_id']==dict(A='0',B='2',C='Q',D='dv',E='specpp',F='svip',G='C')[a]
 other=rr[key+'-A-r'+x['rep']]
 aligned=all(x[n]==other[n] for n in ('n','output_sha','finish'))
 assert int(aligned)==int(x['equal_ar'])
 summary['match']+=aligned
 assert other['gpu']==x['gpu']
 by[key].append(x)
 summary[a]+=1
assert set(summary[a] for a in 'ABCDEFG')=={256}
for k,l in by.items():
 assert len(l)==14 and len(set(x['gpu'] for x in l))==1 and [x['method'] for x in l[:7]]==[x['method'] for x in reversed(l[7:])]
 assert len({(x['rep'],x['method']) for x in l})==14
 ss=defaultdict(set)
 for x in l:ss[x['method']].add((x['output_sha'],x['finish']))
 summary['repeat_disagreements']+=sum(len(v)!=1 for v in ss.values())
events=defaultdict(lambda:[0]*10)
with gzip.open(root/'rounds.csv.gz','rt') as f:
 header=f.readline()
 for line in f:
  key,*v=line.strip().split(',')
  j,start,k,w,L,N,calls=map(int,v)
  x=events[key]
  assert x[0]==j and x[3]+1==start and 0<=L<=k<=15 and w==k+1 and 1<=N<=L+1
  kind=rr[key]['method']
  if kind in 'BC':assert not calls and k==2
  else:assert (kind=='E' and calls==k-1-(k==15) or kind in 'DF' and calls==k-(k==15) or kind=='G' and 1<=calls<k)
  x[0]+=1;x[1]+=k;x[2]+=L;x[3]+=N;x[4]+=calls;x[4+min(4,k)]+=1;x[9]+=int(N<L+1)
assert len(events)==1536
for k,v in events.items():
 assert v==[int(rr[k][name]) for name in 'rounds proposed L N reads k1 k2 k3 k4p clipped'.split()]
def total(sub,k):return sum(int(y[k]) for y in sub)
def rate(sub):return total(sub,'decode_n')/(total(sub,'decode_ns')*1e-9)
for t in table('T1'):
 s=[x for x in r if x['band']==t['band'] and x['method']==t['method']]
 assert len(s)==128
 ck(rate(s),t['decode']);ck(total(s,'n')/(total(s,'total_ns')*1e-9),t['e2e'])
 if t['method']!='A':ck(total(s,'proposed')/total(s,'rounds'),t['avg_k'])
for t in table('T3'):
 q=[x for x in r if x['band']==t['band'] and x['method']==t['method']]
 n=total(q,'rounds')
 for a,b in zip(['proposed','L','N'],['avg_k','avg_L','avg_N']):ck(total(q,a)/n,t[b])
 for a in ('k1','k2','k3','k4p'):ck(100*total(q,a)/n,t[a+'_pct'])
 ck(total(q,'decode_ns')/n*1e-6,t['ms_round'])
 ck(total(q,'reads')*1000/total(q,'n'),t['reads_per_1k'])
for t in table('T4')+table('cells'):
 g=[x for x in r if all(x[k]==t[k] for k in ('band','entropy','method'))]
 assert len(g)==64
 if 'passed' in t:assert total(g,'equal_ar')==int(t['passed'])
 else:ck(rate(g),t['decode'])
for b in ('8K','32K'):
 # Recompute the aggregate ratios via frequency weights, independently of indexing in analyze.py.
 rng=np.random.Generator(np.random.PCG64(446))
 w=[]
 for e in ('low','high'):
  draws=rng.integers(0,32,(10000,32))
  w.append(np.array([np.bincount(x,minlength=32) for x in draws],dtype=np.int64))
 counts=np.column_stack(w)
 keys=[k for e in ('low','high') for k in sorted(by) if by[k][0]['band']==b and by[k][0]['entropy']==e]
 rates={};pt={};agg={}
 for method in 'ABCDEFG':
  obs=[[z for z in by[k] if z['method']==method] for k in keys]
  tokens=np.array([total(z,'decode_n') for z in obs])
  duration=np.array([total(z,'decode_ns') for z in obs])
  rates[method]=(counts@tokens)/(counts@duration)
  pt[method]=tokens/duration;agg[method]=tokens.sum()/duration.sum()
 for s in table('T2'):
  if s['band']!=b:continue
  a,c=s['pair'];ck(100*(agg[a]/agg[c]-1),s['gain'])
  assert sum(pt[a]>pt[c])==int(s['wins'])
  delta=100*(rates[a]/rates[c]-1)
  for key,pct in zip(['lo','hi','lo_family','hi_family'],[2.5,97.5,.3125,99.6875]):
   if s[key]:ck(s[key],np.percentile(delta,pct))
cal=table('calibration');candidate=load('selected')
assert len(cal)==len({t['id'] for t in cal})==736
assert len({t['key'] for t in cal})==32 and {t['key'] for t in cal}=={t['key'] for t in train if t['fold']=='0'}
for t in candidate['scores']:
 x=[v for v in cal if v['label']==t['label']]
 assert len(x)==32;ck(rate(x),t['tps'])
for k,v in candidate['selection'].items():
 top=max(t['tps'] for t in candidate['scores'] if t['label'].startswith(k+'_'))
 ck(top,rate([t for t in cal if t['label']==v['label']]))
result=dict(requests=len(r),unique_prompt_count=len(by),alignment=summary['match'],rounds=sum(v[0] for v in events.values()),repetition_mismatch=summary['repeat_disagreements'],calibration=len(cal),tables='T1,T2,10000 paired bootstrap,T3,T4,cells',integrity='verified' if summary['match']==len(r) else 'divergences retained')
(root/'independent.json').write_text(json.dumps(result,indent=2)+'\n')
print(result)
