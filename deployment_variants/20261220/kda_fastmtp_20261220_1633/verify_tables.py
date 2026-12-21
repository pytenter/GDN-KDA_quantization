"""Independent CPU cross-check, including survival, conditional denominators and paired CIs."""
import sys,json,csv
from pathlib import Path
from collections import defaultdict
import numpy as np
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'Ling_KDA_FastMTP'))
import panel
def compute(r):
 panel_ids,A=panel.original(root.parents[2]/'results/kda_mtp_p26_p27_20261219_1012')
 data=panel.load_scores(r/'native_scores.csv',panel_ids,A)
 old=json.loads((r/'paired_quality.json').read_bytes())
 assert old==panel.report(panel_ids,data)
 table=[];conditional=[];effects=[];per_prompt=[]
 rng=np.random.default_rng(446)
 for band in ['8K','32K']:
  keys=sorted(i for i in A if panel_ids[i]['cell'].startswith(band))
  names=sorted(set(i[0] for i in keys));counts=defaultdict(list)
  for i in keys: counts[panel_ids[i]['cell']].append(i[0])
  rr=np.zeros((10000,len(names)),int)
  for c,v in sorted(counts.items()):
   Q=sorted(set(v))
   rr[:,[names.index(x) for x in Q]]=rng.multinomial(len(Q),[1/len(Q)]*len(Q),size=len(rr))
  weights=rr[:,[names.index(i[0]) for i in keys]]
  n=weights.sum(1)
  L={q:np.array([rows[i][0] for i in keys],int) for q,rows in data.items()}
  for q,t in L.items():
   info=old[band]['arms'][q]
   probs={};prev=np.ones_like(t)
   for j in range(1,16):
    num=int((t>=j).sum());den=int(prev.sum());prev=t>=j
    s=num/len(t);probs[f'ge{j}']=s
    assert s==info['survival'][j-1]
    conditional.append(dict(band=band,arm=q,j=j,accepted=num,at_risk=den,n=len(t),unconditional=s,conditional=num/den if den else ''))
   for k in [2,3,4,5,8,15]:assert np.minimum(t,k).sum()/len(t)==info[f'L{k}']
   table.append(dict(band=band,arm=q,n=len(t),questions=len(names),**{k:v for k,v in probs.items() if int(k[2:])<=5},L5=info['L5'],L8=info['L8'],L15=info['L15'],censored=probs['ge15']))
   for key in names:
    x=t[[i[0]==key for i in keys]]
    per_prompt.append(dict(band=band,key=key,arm=q,n=len(x),L5=np.minimum(x,5).mean(),**{f'ge{j}':(x>=j).mean() for j in range(1,6)}))
  for base in ('S1','A'):
   for metric in ('L5','L8','L15','ge1','ge2','ge3','ge4','ge5'):
    def y(x):return np.minimum(x,int(metric[1:])) if metric.startswith('L') else (x>=int(metric[2:])).astype(int)
    d=y(L['R4'])-y(L[base])
    b=(weights@d)/n;lo,hi,simlo,simhi=np.quantile(b,[.025,.975,.00625,.99375])
    if metric=='L5':
     v=old[band]['paired_L5']['R4-'+base]
     assert np.allclose([d.mean(),lo,hi,simlo,simhi],[v['delta'],*v['ci95'],*v['simultaneous_4']],atol=1e-15,rtol=0)
    effects.append(dict(band=band,contrast='R4-'+base,metric=metric,delta=d.mean(),lo95=lo,hi95=hi,lo_sim4=simlo if metric=='L5' else '',hi_sim4=simhi if metric=='L5' else '',positive=int((d>0).sum()),negative=int((d<0).sum()),ties=int((d==0).sum())))
 for f,values in [('quality',table),('conditional',conditional),('effects',effects),('per_question',per_prompt)]:
  with (r/(f+'.csv')).open(newline='') as fp:
   rows=list(csv.DictReader(fp))
  assert len(rows)==len(values)
  for row, expected in zip(rows,values):
   assert set(row)==set(expected)
   for name,val in expected.items():
    if isinstance(val,str): assert row[name]==val
    else: assert np.isclose(float(row[name]),val,atol=1e-12,rtol=1e-12)
 print('complete',len(A)*3,'rows',len(table),'cells',len(effects),'paired estimates')
if __name__=='__main__':compute(Path(sys.argv[1]))
