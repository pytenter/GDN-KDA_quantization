"""Freeze independent Ling training traces, exclude incomplete target horizons."""
from pathlib import Path
from runner import read,rows,ids,h,put
import csv
def pack():
 meta=rows('results/extra_inputs.csv');assert len(meta)==128
 used=set();proof=[];features=[]
 for r in meta:
  key=r['key'];assert r['role']=='train' and key not in used
  used.add(key)
  p=Path('private/extra')/(key+'.json')
  a=read(p);assert a['cap']==192 and a['input_sha']==r['ling_sha256'] and a['output_sha']==ids(a['ids'])
  valid=0;pos=1
  for x in a['trace']['rounds']:
   assert x['before']==pos and 0<x['N']<=1+x['L']<=16 and x['ext_split']==16 and x['k']==15
   if a['n']-pos>=16:
    assert len(x['prob'])==15 and x['N']==1+x['L']
    features.append(dict(key=key,anchor=pos,L=x['L'],**{f'p{i}':v for i,v in enumerate(x['prob'],1)}))
    valid+=1
   pos+=x['N']
  assert pos==a['n']
  proof.append(dict(key=key,group=r['group'],n=a['n'],end=a['finish']['type'],rounds=len(a['trace']['rounds']),retained=valid,output_sha=a['output_sha'],receipt_sha=h(p.read_bytes())))
 for name,data in [('extra_features',features),('extra_receipts',proof)]:
  with open('results/'+name+'.csv','w',newline='') as f:
   w=csv.DictWriter(f,list(data[0]));w.writeheader();w.writerows(data)
 print('retained',len(features),len(proof))
if __name__=='__main__':pack()
