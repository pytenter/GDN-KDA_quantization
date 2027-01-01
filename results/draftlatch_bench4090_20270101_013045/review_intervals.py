"""CPU-only independent bootstrap from paired times and the fixed ID/strata manifest.
No question text, token IDs or GPU environment required. The extra RB sensitivity
keeps both same-rendering observations together and does not replace main estimates.
"""
from pathlib import Path
import csv,math,sys,hashlib,collections
import numpy as np
dst=Path(sys.argv[1]);manifest=Path(sys.argv[2]);out=Path(sys.argv[3])
def rows(p):
 with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def check(a,b):assert math.isclose(float(a),float(b),abs_tol=1e-8,rel_tol=1e-9),(a,b)
def q(x,family=False):
 p=.025/(6 if family else 1)
 return np.nanquantile((x-1)*100,[p,1-p])
plan={z['id']:z for z in rows(manifest)}
assert len(plan)==354
a0,a1='RB-00-0932','RB-00-2255'
assert plan[a0]['stratum']==plan[a1]['stratum'] and plan[a0]['split']==plan[a1]['split']=='holdout'
N=50000;result=[]
def draws(group,k,repeat=False):
 b=collections.defaultdict(dict)
 for tr in group:
  u=tr['unit']; task=tr['dataset']
  st=plan[u]['stratum'] if task=='RB' else task
  key=plan[u]['stratum'] if task=='LF' else (a0 if repeat and u==a1 else u)
  x=np.array([float(tr[f]) for f in ('svip_decode_s','dl_decode_s','output_tokens')])
  x[-1]-=1
  b[st][key]=b[st].get(key,np.zeros(3))+x
 rng=np.random.default_rng(k)
 totals=np.zeros((N,3))
 for block in b.values():
  p=len(block)
  mat=rng.multinomial(p,[1/p]*p,size=N)
  for col,obs in enumerate(block.values()):totals+=mat[:,col,None]*obs
 return np.divide(totals[:,0],totals[:,1],out=np.full(N,np.nan),where=(totals[:,2]>0)&(totals[:,1]>0))
for ph,k in [('01_pilot',446),('02_holdout',546)]:
 pairs=rows(dst/f'{ph}_pairs.csv')
 assert len(pairs)==(236 if k==446 else 472)
 eff={(x['model'],x['dataset']):x for x in rows(dst/f'{ph}_effects.csv') if x['metric']=='decode'}
 for m in ('9B','4B'):
  dist=[];alt=[]
  for i,d in enumerate(('RB','LF','AH','GM')):
   e=eff[m,d]
   if d!='GM':
    part=sorted((z for z in pairs if z['model']==m and z['dataset']==d),key=lambda r:r['unit'])
    assert len(part)==len({x['unit'] for x in part})
    assert all(plan[x['unit']]['split']==ph.split('_')[1] for x in part)
    tokens=sum(int(x['output_tokens'])-1 for x in part)
    for a in ('dl','svip'):
     check(e[a+'_tps'],tokens/math.fsum(float(x[a+'_decode_s']) for x in part))
    z=draws(part,k+i);dist.append(z)
    w=draws(part,k+i,True) if d=='RB' and k==546 else z
    alt.append(w)
   else:
    z=np.cbrt(np.prod(dist,axis=0));w=np.cbrt(np.prod(alt,axis=0))
   check(e['gain_pct'],100*(float(e['dl_tps'])/float(e['svip_tps'])-1))
   lo,hi=q(z);check(e['lo95'],lo);check(e['hi95'],hi)
   if d!='GM':
    lo6,hi6=q(z,True);check(e['lower_family'],lo6);check(e['upper_family'],hi6)
   if d=='RB' and k==546:
    l2,h2=q(w);l6,h6=q(w,True)
    result.append(dict(phase=ph,model=m,task=d,draws=N,cluster_lo95=l2,cluster_hi95=h2,cluster_lower_family=l6,cluster_upper_family=h6))
with out.open('x') as f:
 writer=csv.DictWriter(f,fieldnames=list(result[0]));writer.writeheader();writer.writerows(result)
print('PASS paired throughput and confidence bounds on 16 contrasts, including 12 adjusted intervals')
