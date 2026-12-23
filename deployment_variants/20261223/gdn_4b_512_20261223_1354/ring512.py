"""Reconstruct each qualification transition independently of the online validator."""
from pathlib import Path
import json,csv
def get(f):return json.loads(f.read_bytes())
rows=[]
for d in (0,1):
 p=Path('out')/('qual'+str(d))
 ref=get(next((Path(__import__('os').environ['LAST'])/'out'/('prear'+str(d))/'requests').glob('*.json')))
 for f in sorted((p/'requests').glob('*.json')):
  x=get(f)
  assert x['ids']==ref['ids'] and x['finish']==ref['finish']
  a,b,c=0,0,0
  for r in get(p/'rounds'/f.name):
   w=r['k']+1;n=r['after']-r['before']
   u=x['input_tokens']+r['before']-1
   assert r['verify_positions']==list(range(u,u+w))
   assert r['candidates'][0]==ref['ids'][r['before']-1]
   rejected=next((i for i,(p1,p2) in enumerate(zip(r['candidates'][1:],r['argmax']))if p1!=p2),w-1)
   assert len(r['raw_emitted'])==rejected+1 and r['raw_emitted']==r['argmax'][:rejected+1]
   assert r['raw_emitted'][:n]==ref['ids'][r['before']:r['after']]
   c=int(c or a>16)
   assert r['ring_before']==[a,b,c]
   update=rejected+1
   na=update if c else a+update
   nb=(a+b)%32 if c else b
   nc=int(na+2*w>32)
   assert r['ring_after']==[na,nb,nc] and (na+nb)%32==(r['before']-1+update)%32
   assert 0<na<=32 and n<=update and (n==update or r['after']==x['output_tokens'])
   rows.append(dict(gpu=d,key=x['key'],method=x['method'],start=u,k=w-1,width=w,first_rejected=rejected+1 if rejected<w-1 else '',accepted_raw=rejected,delivered=n,wp_before=a,base_before=b,flush=c,wp_after=na,base_after=nb,next_flag=nc,rejected_suffix_not_committed=int(rejected<w-1),end_cropped=int(n<update),a1_match=1))
   a,b,c=na,nb,nc
assert len(rows)>760 and {r["width"] for r in rows}==set(range(2,17))
with open('qualification_rounds.csv','w',newline='')as f:
 w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
print(len(rows),'valid;',sum(x['end_cropped'] for x in rows),'end crops')
