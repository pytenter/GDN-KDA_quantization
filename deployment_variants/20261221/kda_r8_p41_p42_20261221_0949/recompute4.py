"""Independent numerical checks. Requires only the sanitized CSVs and NumPy."""
from pathlib import Path
from collections import Counter,defaultdict
import sys,json,csv,gzip,statistics,math
import numpy as np
def eq(x,y,tol=2e-8):
 assert math.isclose(float(x),float(y),rel_tol=1e-9,abs_tol=tol),(x,y)
def verify(p,deep=True):
 def rd(name):
  with open(p/(name+'.csv'),encoding='utf8',newline='') as f:return list(csv.DictReader(f))
 def total(v,f):return sum(int(q[f]) for q in v)
 def pick(a,**opts):
  z=[u for u in a if all(str(v)==u[k] for k,v in opts.items())]
  assert len(z)==1,(len(z),opts)
  return z[0]
 bands=['8K','32K']
 ff=rd('fixed_times');anchors=rd('anchors');t2=rd('T2');t5=rd('T5');oof=rd('oof')
 assert len(ff)==3690 and len(anchors)==246 and len(t2)==44
 known={};L={(x['key'],int(x['anchor'])):int(x['L']) for x in anchors}
 for r in ff:
  i=(r['key'],int(r['anchor']));k=int(r['k']);N=1+min(k,L[i])
  ns=sorted(int(r[t]) for t in ('ns1','ns2','ns3'))
  assert N==int(r['N']) and int(r['med_ns'])==ns[1] and ns[0]>0 and (i,k) not in known
  known[i,k]=(N,ns[1])
 assert len(oof)==984
 decisions={}
 for r in oof:
  i=(r['key'],int(r['anchor']));k=int(r['k']);tag=r['method']
  assert known[i,k]==(int(r['N']),int(r['wall_ns']))
  assert r['method']!='C0' or k==2
  assert (i,tag) not in decisions
  decisions[i,tag]=k
 for b,n in zip(bands,[127,119]):
  cases=[(r['key'],int(r['anchor'])) for r in anchors if r['band']==b];assert len(cases)==n
  fixed=[sum(known[i,k][0] for i in cases)*1e9/sum(known[i,k][1] for i in cases) for k in range(1,16)]
  for r in t2:
   if r['band']!=b:continue
   ks=[int(z) for z in r['method'].split(',')]
   if len(ks)==1:rho=fixed[ks[0]-1];choices=ks*n
   else:
    lo,hi=0,1e6
    def win(i,k):return known[i,k][0]-rho*(known[i,k][1]/1e9)
    for _ in range(75):
     rho=(lo+hi)/2
     if math.fsum(max(win(i,k) for k in ks) for i in cases)>0:lo=rho
     else:hi=rho
    choices=[max(ks,key=lambda k:win(i,k)) for i in cases]
   eq(rho,r['tok_s']);eq(100*(rho/max(fixed)-1),r['delta_best_pct']);eq(100*(rho/fixed[2]-1),r['delta_k3_pct'])
   assert [int(r['k'+str(k)]) for k in range(1,16)]==[choices.count(k) for k in range(1,16)]
   eq(sum(known[i,k][0] for i,k in zip(cases,choices)),r['total_N'])
   eq((float(r['total_N'])/max(fixed)-float(r['seconds']))*1e6/n,r['budget_us'])
   assert int(r['best_fixed'])==fixed.index(max(fixed))+1
  rhos=[]
  for m in ('C0','C1','C2','C3'):
   z=pick(t5,method=m,band=b)
   d=[known[i,decisions[i,m]] for i in cases]
   v=sum(x[0] for x in d)*1e9/sum(x[1] for x in d)
   eq(z['tok_s'],v);rhos.append(v)
   eq(z['first_continue_pct'],sum(decisions[i,m]>2 for i in cases)*100/n)
   for k in range(1,16):eq(z['k'+str(k)],sum(decisions[i,m]==k for i in cases))
  x=pick(rd('T5_delta'),band=b)
  for j in range(1,4):eq(x[f'C{j}_C0'],rhos[j]-rhos[0])
  eq(x['interaction_tok_s'],rhos[3]-rhos[1]-rhos[2]+rhos[0])
 if not deep:return dict(prefixes=246,times=11070,actions=984)
 t6=rd('T6');costs=rd('cost_wall');med=defaultdict(dict)
 assert len(costs)==8856
 for r in costs:
  i=(r['key'],int(r['anchor']));m=r['method'];k=3 if r['step']=='fixed' else decisions[i,m]
  assert int(r['k'])==k and int(r['width'])==k+1 and int(r['N'])==known[i,k][0]
  v=med[r['band'],m,r['step'],i]
  assert int(r['rep']) not in v
  v[int(r['rep'])]=int(r['wall_ns'])
 assert len(med)==2952 and all(set(d)=={1,2,3} for d in med.values())
 for r in t6:
  b=r['band'];m=r['method'];c={}
  for q in ['fixed','live','preset']:
   g=[(known[i,3 if q=='fixed' else decisions[i,m]][0],sorted(d.values())[1]) for (l,t,s,i),d in med.items() if (l,t,s)==(b,m,q)]
   n=sum(y[0] for y in g);ns=sum(y[1] for y in g);v=n*1e9/ns
   eq(r[q if q!='fixed' else 'fixed3'],v);c[q]=n,ns,v
  eq(r['net_pct'],100*(c['live'][2]/c['fixed'][2]-1));eq(r['gross_pct'],100*(c['preset'][2]/c['fixed'][2]-1))
  eq(r['budget_us'],(c['preset'][0]*1e9/c['fixed'][2]-c['preset'][1])/1000/len(g))
  eq(r['extra_us'],(c['live'][1]-c['preset'][1])/1000/len(g))
 a=rd('requests');assert len(a)==864 and len({(x['card'],x['key'],x['method'],x['rep']) for x in a})==864
 jobs=rd('jobs')
 groups=defaultdict(list);strata=defaultdict(set);sig={};byseq={}
 for x in a:
  k=x['key'];card=x['card'];i=int(x['seq']);j=jobs[i]
  assert all(j[w]==x[w] for w in ('card','key','rep','method','seq'))
  fingerprint=(x['input_sha'],x['output_sha'],x['n'],x['stop'])
  assert sig.setdefault(k,fingerprint)==fingerprint and int(x['a1_match'])==1
  assert int(x['decode_ns'])+int(x['ttft_ns'])==int(x['total_ns']) and int(x['decode_n'])==int(x['n'])-1
  groups[card,x['band'],x['method']].append(x)
  strata[x['band'],x['entropy'],x['fold']].add(k);byseq[i]=x
 assert len(sig)==32 and len(groups)==18 and len(strata)==16
 sums=defaultdict(lambda:[0]*6)
 with gzip.open(p/'rounds.csv.gz','rt') as f:
  next(f)
  for line in f:
   seq,turn,pre,k,w,l,n,raw,steps,reason=line.strip().split(',')
   seq,turn,pre,k,w,l,n,raw=map(int,[seq,turn,pre,k,w,l,n,raw]);z=sums[seq]
   assert w==k+1 and pre==1+z[1] and z[0]==turn and 0<=l<=k<=15 and n==min(l+1,int(byseq[seq]['n'])-pre)
   acts=0 if not steps else 1+steps.count('|')
   if byseq[seq]['method'].startswith('C'):
    assert acts==k-1
    for idx,event in enumerate(steps.split('|'),1):
     m,b,y=map(int,event.split(':'));assert idx==m<=b<=15 and (y==-1 if m<acts else y==k) and (y==m+1 if b<=m+1 else y==-1)
   else:assert not steps and k==3
   z[0]+=1;z[1]+=n;z[2]+=k;z[3]+=l;z[4]+=acts;z[5]+=raw-n
 for i,x in byseq.items():assert sums[i]==[int(x[k]) for k in ('rounds','decode_n','proposed','L','decisions','crop')]
 rng=np.random.default_rng(446);weights={}
 for b in bands:
  # Draw whole prompt pairs. Counts, not latency averages, weight each original prompt.
  keys=[k for ix in sorted(strata) if ix[0]==b for k in sorted(strata[ix])]
  draws=rng.integers(0,2,size=160000).reshape(10000,8,2).sum(-1)
  counts=np.stack((2-draws,draws),axis=2).reshape(10000,16)
  weights[b]=keys,counts
 final=rd('T7');base={};each={};bs={}
 for (c,b,m),rs in groups.items():
  assert len(rs)==48
  keys,multi=weights[b];r=pick(final,card=c,band=b,method=m)
  eq(r['mean_N'],total(rs,'decode_n')/total(rs,'rounds'));eq(r['mean_k'],total(rs,'proposed')/total(rs,'rounds'))
  eq(r['reads_per_k'],1000*total(rs,'decisions')/total(rs,'decode_n'))
  eq(r['first_s'],total(rs,'ttft_ns')/48e9)
  for metric,n,t in [('decode','decode_n','decode_ns'),('e2e','n','total_ns')]:
   i=c,b,m,metric
   rows=np.array([[total([z for z in rs if z['key']==k],f) for f in [n,t]] for k in keys],np.int64)
   base[i]=rows[:,0].sum()*1e9/rows[:,1].sum();eq(base[i],r[metric+'_tok_s'])
   each[i]=rows[:,0]*1e9/rows[:,1]
   bs[i]=(multi@rows[:,0])*1e9/(multi@rows[:,1])
   for rep in range(1,4):
    y=[z for z in rs if int(z['rep'])==rep]
    eq(pick(rd('T7_repeats'),card=c,band=b,method=m,rep=rep)[metric+'_tok_s'],total(y,n)*1e9/total(y,t))
 pairs=rd('T7_pairs')
 for r in pairs:
  key=r['band'];c=r['card'];m=r['method'];q=r['baseline'];metric=r['metric']
  mult=1;v=1;delta=[]
  for b in bands if key=='both' else [key]:
   i=c,b,m,metric;j=c,b,q,metric
   mult=mult*base[i]/base[j];v=v*bs[i]/bs[j]
   delta.extend(each[i]-each[j])
  if key=='both':mult=math.sqrt(mult);v=np.sqrt(v)
  eq(r['gain_pct'],100*(mult-1));alpha=(100-float(r['confidence']))/200
  eq(r['lower'],100*(np.percentile(v,alpha*100)-1));eq(r['upper'],100*(np.percentile(v,100*(1-alpha))-1))
  assert sum(x>0 for x in delta)==int(r['wins']) and sum(x<0 for x in delta)==int(r['losses'])
 for x in rd('T8'):
  y=pick(pairs,baseline=x['baseline'],primary=1)
  eq(x['low975'],y['lower']);eq(x['high975'],y['upper']);eq(x['combined_pct'],y['gain_pct'])
 return dict(prefixes=246,branches=3690,times=11070,controller_pairs=984,controller_wall=8856,requests=864,rounds=sum(z[0] for z in sums.values()),intervals=len(pairs),replicates=10000)
if __name__=='__main__':
 print(json.dumps(verify(Path(sys.argv[1])),indent=2))
