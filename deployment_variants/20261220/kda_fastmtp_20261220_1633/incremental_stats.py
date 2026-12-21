"""Cost-matched, offline estimates only. No speed claim for adaptive controllers."""
import numpy as np,csv,json
from pathlib import Path
from runner import read,rows
from score import table
def summary(rows,g):
 # Per-prefix robust wall time and matched actual commitments. No averaging per-row rates.
 t=np.array([[r['wall_med_ms'] for r in v] for v in rows])
 u=np.array([[r['N'] for r in v] for v in rows])
 ii=np.arange(len(t))
 def ratio(k):
  return u[ii,k].sum()/t[ii,k].sum()
 def oracle(limit):
  x=0.
  for j in range(64):
   k=(u[:,:limit]-x*t[:,:limit]).argmax(1);z=ratio(k)
   if abs(z-x)<1e-13:break
   x=z
  assert abs((u[:,:limit]-z*t[:,:limit]).max(1).sum())<1e-6
  return k
 fixed=max(range(5),key=ratio)
 fixed_all=max(range(15),key=ratio)
 real=np.array([v[0]['selected']-1 for v in rows])
 out=[]
 for name,k in [('fixed_1to5',np.full(len(t),fixed)),('fixed_1to15',np.full(len(t),fixed_all)),('frozen_C5-11',real),('oracle_1to5',oracle(5)),('oracle_1to15',oracle(15))]:
  z=ratio(k)
  out.append(dict(**g,method=name,n=len(t),mean_k=(k+1).mean(),N=u[ii,k].mean(),mean_ms=t[ii,k].mean(),ratio_vs_fixed5=z/ratio(fixed),ratio_vs_fixed15=z/ratio(fixed_all),overhead_allowance_ms_vs_fixed15=(u[ii,k].sum()/ratio(fixed_all)-t[ii,k].sum())/len(t)))
 return out
def go():
 base=rows('results/native_scores.csv')
 panel={(x['key'],x['anchor']):x['cell'].split('-')[0] for x in rows('fixed/panel.csv')}
 allrows=[];stats=[];cost=[]
 for q in ['A','R4']:
  if not Path('incremental/raw',q,'complete.json').exists():continue
  for band in ['8K','32K']:
   blocks=[]
   for b in base:
    if b['arm']!=q or panel[b['key'],b['anchor']]!=band:continue
    p=Path('incremental/raw')/q/(b['key']+'.json')
    attempt=read(p)['attempt']
    x=read(Path('incremental/ops')/attempt/(b['key']+'-'+b['anchor']+'.inc'))
    assert (x['key'],x['arm'],x['anchor'],x['chain'])==(b['key'],q,int(b['anchor']),b['candidate_sha'])
    records=[]
    for k in range(1,16):
     ts=np.array(x['timing'][str(k)])/1e6
     e=x['events'][str(k)];assert len(ts)==3 and all(ts>0) and e['target']['ms']>0
     records.append(dict(band=band,key=x['key'],anchor=x['anchor'],arm=q,k=k,N=min(int(b['L15']),k)+1,selected=x['selected']['k'],m=x['selected']['m'],wall_med_ms=np.median(ts),wall1=ts[0],wall2=ts[1],wall3=ts[2],verify_gpu_ms=e['target']['ms'],proposal_gpu_ms=e['proposal']['ms'],extend_gpu_ms=e['extend']['ms']))
    blocks.append(records);allrows.extend(records)
   assert len(blocks)=={'8K':127,'32K':119}[band]
   stats.extend(summary(blocks,dict(arm=q,band=band)))
   for k in range(15):
    v=[block[k] for block in blocks]
    cost.append(dict(arm=q,band=band,k=k+1,**{f:np.mean([r[f] for r in v]) for f in ('N','wall_med_ms','verify_gpu_ms','proposal_gpu_ms','extend_gpu_ms')}))
 assert stats
 table('offline_branches.csv',allrows);table('offline_summary.csv',stats);table('offline_cost.csv',cost)
if __name__=='__main__':go()
