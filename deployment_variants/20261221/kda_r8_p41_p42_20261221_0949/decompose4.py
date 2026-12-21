"""Describe unrealized oracle headroom without changing any online decisions."""
from stats4 import *
def diagnose(p):
 anchors=rd(p/'anchors.csv');costs=rd(p/'fixed_times.csv');t2=rd(p/'T2.csv')
 oof=rd(p/'oof.csv');t5=rd(p/'T5.csv')
 z={(r['key'],r['anchor'],int(r['k'])):(int(r['N']),int(r['med_ns'])) for r in costs}
 real={(r['key'],r['anchor']):int(r['k']) for r in oof if r['method']=='C3'}
 allrows=[];aggregate=[]
 for b in BANDS:
  t={r['method']:float(r['tok_s']) for r in t2 if r['band']==b}
  fixed=max(t[str(i)] for i in range(1,16));o23=t['2,3'];o25=t['2,3,4,5'];full=t[','.join(str(i) for i in range(1,16))]
  gross=next(float(r['tok_s']) for r in t5 if r['method']=='C3' and r['band']==b)
  subset=[r for r in anchors if r['band']==b]
  cells=Counter()
  for r in t2:
   if r['kind']!='oracle' or r['band']!=b:continue
   ks=list(map(int,r['method'].split(',')));rho=float(r['tok_s']);n=0;ns=0
   for a in subset:
    key,pos=a['key'],a['anchor']
    def utility(k):
     N,T=z[key,pos,k]
     return N-T*rho*1.e-9
    best=max(ks,key=utility);k=real[key,pos]
    if len(ks)==2:cells[k,best]+=1
    v,w=z[key,pos,best];n+=v;ns+=w
    allrows.append(dict(key=key,anchor=pos,band=b,domain=r['method'],oracle=best,C3=k,N=v,ns=w,C3_admissible=int(k in ks),regret_us=(utility(best)-utility(k))*1e6/rho if k in ks else 'NA'))
   assert abs(n*1e9/ns-rho)<1.e-7
  assert len(subset)==sum(cells.values()) and set(x for x,y in cells)<={2,3}
  aggregate.append(dict(band=b,best_fixed=fixed,full_pct=gain(full,fixed),K25_pct=gain(o25,fixed),K23_pct=gain(o23,fixed),C3_gross_pct=gain(gross,fixed),
    outside25_pp=100*(full-o25)/fixed,adding45_pp=100*(o25-o23)/fixed,choice23_pp=100*(o23-gross)/fixed,
    captured23_pct=100*(gross-fixed)/(o23-fixed),captured_full_pct=100*(gross-fixed)/(full-fixed),
    C3_2_ideal2=cells[2,2],C3_2_ideal3=cells[2,3],C3_3_ideal2=cells[3,2],C3_3_ideal3=cells[3,3]))
 dump(p/'oracle_actions.csv',allrows);dump(p/'oracle_gap.csv',aggregate)
 return aggregate
if __name__=='__main__':print(diagnose(Path(sys.argv[1])))
