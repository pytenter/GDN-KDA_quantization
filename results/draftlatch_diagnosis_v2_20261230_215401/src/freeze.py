import csv,random,os,json,hashlib
from pathlib import Path
p=Path(os.environ['ROW'])/'requests.csv'
req=[r for r in csv.DictReader(p.open())if r['phase']=='01_dev' and r['arm']=='ar']
rand=random.Random(446); result=[]
for d in ['MT','GSM','HE','8K','32K']:
 pool=lambda m:sorted(set(x['unit'] for x in req if x['dataset']==d and x['model']==m))
 assert pool('9B')==pool('4B')
 for j,u in enumerate(rand.sample(pool('9B'),2)):
  for t in ([1,2] if d=='MT' else [1]):
   q=[x for x in req if x['unit']==u and int(x['turn'])==t]
   assert len(q)==2 and q[0]['cap']==q[1]['cap']
   result.append(dict(dataset=d,unit=u,turn=t,cap=int(q[0]['cap']),rep4way=int(j==0 and t==1),card_9B=0,card_4B=1))
assert len(result)==12
with open('public/panel.csv','w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(result[0]));w.writeheader();w.writerows(result)
print(hashlib.sha256(Path('public/panel.csv').read_bytes()).hexdigest())
