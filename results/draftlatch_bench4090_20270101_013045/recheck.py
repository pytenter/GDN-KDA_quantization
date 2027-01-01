"""Offline reproduction from the audited anonymous times, split labels and numeric group IDs."""
from pathlib import Path
import numpy as np, math, csv, collections, hashlib, sys
assert __debug__
home=Path(__file__).resolve().parent
def load(relative):
 with (home/relative).open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def equal(original,calc):
 assert math.isclose(float(original),float(calc),rel_tol=1e-9,abs_tol=1e-8),(original,calc)
for prefix in ('share','extra'):
 for line in (home/prefix/'SHA256SUMS').read_text().splitlines():
  checksum,f=line.split('  ');assert Path(f).name==f and hashlib.sha256((home/prefix/f).read_bytes()).hexdigest()==checksum
subjects=load('strata.csv');plan={v['id']:v for v in subjects}
assert len(plan)==len(subjects)==354
arms=['ar','svip-tuned','single104'];store={}
for v in load('extra/timing.csv'):
 k=v['unit'];m=v['model'];a=v['arm']
 assert (k,m,a) not in store and a in arms and m in ('9B','4B')
 assert v['phase'].endswith(plan[k]['split']) and plan[k]['suite']==v['dataset']
 assert int(v['decode_tokens'])+1==int(v['output_tokens'])<=1024
 store[k,m,a]=v
assert len(store)==2124
n=50000;checked=0;adjusted=0
for ph,seed in [('01_pilot',446),('02_holdout',546)]:
 target={(r['model'],r['dataset'],r['metric']):r for r in load(f'share/{ph}_effects.csv')}
 mech={(r['model'],r['dataset']):r for r in load(f'share/{ph}_mechanism.csv')}
 for m in ('9B','4B'):
  for metric,tok,sec in [('decode','decode_tokens','decode_seconds'),('e2e','output_tokens','seconds')]:
   rates=[];draws=[]
   for di,d in enumerate(['RB','LF','AH','GM']):
    if d!='GM':
     ids=sorted(k for k in plan if plan[k]['suite']==d and ph.endswith(plan[k]['split']))
     records=[[store[k,m,a] for k in ids] for a in arms]
     assert all(len({(e['output_tokens'],e['stop']) for e in t})==1 for t in zip(*records))
     time=np.array([[float(e[sec]) for e in col] for col in records])
     lengths=np.array([int(e[tok]) for e in records[0]])
     r=lengths.sum()/time.sum(axis=1);rates.append(r)
     if metric=='decode':
      q=mech[m,d]; valid=lengths>0
      equal(q['wins'],sum(valid & (time[1]>time[2])))
      equal(q['valid'],sum(valid));equal(q['cap1024'],sum(e['stop']=='length' for e in records[0]))
      for a,grp in zip(['svip','dl'],[1,2]):
       nr=sum(int(z['rounds']) for z in records[grp])
       equal(q[a+'_round_ms'],1000*time[grp].sum()/nr)
       equal(q[a+'_depth'],sum(int(z['proposed']) for z in records[grp])/nr)
       equal(q[a+'_delivered'],lengths.sum()/nr)
     blocks=collections.defaultdict(dict)
     for j,k in enumerate(ids):
      st=plan[k]['stratum']; b=blocks[st if d=='RB' else d];key=st if d=='LF' else k
      b[key]=b.get(key,np.zeros(3))+np.array([time[1,j],time[2,j],lengths[j]])
     rng=np.random.default_rng(seed+di); sums=np.zeros((n,3))
     for b in blocks.values():
      h=len(b); w=rng.multinomial(h,np.repeat(1/h,h),size=n)
      sums+=w@np.array(list(b.values()))
     v=np.divide(sums[:,0],sums[:,1],where=(sums[:,2]>0)&(sums[:,1]>0),out=np.full(n,np.nan));draws.append(v)
    else:
     r=np.prod(rates,axis=0)**(1/3);v=np.prod(draws,axis=0)**(1/3)
    t=target[m,d,metric]; checked+=1
    for col,z in zip(['ar_tps','svip_tps','dl_tps'],r):equal(t[col],z)
    equal(t['delta_tps'],r[2]-r[1]);equal(t['gain_pct'],100*(r[2]/r[1]-1))
    q=np.nanquantile(100*(v-1),[.025,.975,.025/6,1-.025/6])
    equal(t['lo95'],q[0]);equal(t['hi95'],q[1])
    if d!='GM' and metric=='decode':
     adjusted+=1;equal(t['lower_family'],q[2]);equal(t['upper_family'],q[3])
assert (checked,adjusted)==(32,12)
print('PASS: 2,124 timings, 708 matched triplets, 32 rate contrasts and paired 95% intervals, 12 Bonferroni intervals, 12 mechanism rows.')
