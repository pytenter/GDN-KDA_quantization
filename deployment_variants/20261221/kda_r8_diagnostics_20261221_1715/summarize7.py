"""Recompute offline gross and two distinct fee scenarios. No natural generation estimates."""
from collections import defaultdict,Counter
from pathlib import Path
import csv,sys,json,statistics as st
def read(p):
 with open(p) as f:return list(csv.DictReader(f))
def save(p,w):
 tmp=p.with_suffix('.tmp')
 with open(tmp,'w') as f:
  d=csv.DictWriter(f,fieldnames=list(w[0]),lineterminator='\n')
  d.writeheader();d.writerows(w)
 tmp.replace(p)
def run(pub):
 for mode,file in [('fee','paths'),('once','single_paths')]:
  data=read(pub/(file+'.csv'));by=defaultdict(list)
  for r in data:by[r['band'],r['variant']].append(r)
  tab=[]
  for (b,v),rows in by.items():
   n=len(rows);assert n==(127 if b=='8K' else 119) and len({(x['key'],x['anchor']) for x in rows})==n
   def total(k):return sum(int(x.get(k,0)) for x in rows)
   k=Counter(int(x['k']) for x in rows)
   delta=[int(x['N'])-int(x['N3']) for x in rows]
   assert all(int(x['N'])==1+min(int(x['k']),int(x['L'])) for x in rows)
   base=total('N3')*1e9/total('ns3');t=total('ns');N=total('N')
   rate=N*1e9/t
   a=dict(band=b,variant=v,n=n,k=sum(i*x for i,x in k.items())/n,k4plus=sum(x for i,x in k.items() if i>=4),n3=total('N3'),N=N,plus=sum(max(0,x) for x in delta),lost=sum(max(0,-x) for x in delta),net=sum(delta),
    segment3=base,gross_tok_s=rate,gross_pct=100*(rate/base-1),break_even_us=(N*1e9/base-t)/1000/n,plus1_us=(N*1e9/(1.01*base)-t)/1000/n,
    **{f'k{i}':k[i] for i in range(1,16)})
   if mode=='fee':
    y1=total('continue1');y2=total('continue2')
    price=total('priced_ns')+total('initial_ns');actual=total('actual_cost_model_ns')+total('initial_ns')
    a.update(b1=y1,b2=y2,read_per=(n+y1+y2)/n,recheck=sum(int(x['last'])>1 for x in rows),
     initial_us=total('initial_ns')/1e3/n,priced_us=price/1e3/n,actual_us=actual/1e3/n,modeled_pct=(N*1e9/(t+price)/base-1)*100,reprice_pct=(N*1e9/(t+actual)/base-1)*100)
   tab.append(a)
  save(pub/(mode+'_summary.csv'),tab)
if __name__=='__main__':run(Path(sys.argv[1]))
