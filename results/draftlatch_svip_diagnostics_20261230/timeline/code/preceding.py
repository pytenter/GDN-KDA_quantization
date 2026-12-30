from collections import Counter,defaultdict
from pathlib import Path
import csv,gzip,hashlib,json,os,sys
orig=Path(os.environ['ORR'])
pool=defaultdict(dict)
for r in json.load(open(sys.argv[1]))['rows']:
 if r['layout']!=14:continue
 assert r['matches_orig']
 pool[(r['model'],r['dataset'],r['unit'],str(r['turn']))][r['method']]=r['path']
links={};paths=defaultdict(list)
for r in csv.DictReader(open(orig/'requests.csv')):
 a=r['method']
 if a not in ('svip-tuned','linearTau11'):continue
 k=(r['model'],r['dataset'],hashlib.sha256(r['unit'].encode()).hexdigest()[:16],r['turn'])
 if k not in pool or len(pool[k])!=3:continue
 links[r['job_id']]=k,a
for s in ['speed','short']:
 with gzip.open(orig/(s+'_rounds.csv.gz'),'rt') as f:
  it=csv.reader(f);next(it)
  for row in it:
   if row[0] in links:paths[links[row[0]]].append(list(map(int,row[2:6])))
out=[]
for (k,a),v in paths.items():
 assert hashlib.sha256(json.dumps(v,separators=(',',':')).encode()).hexdigest()[:20]==pool[k][a]
 if a!='linearTau11':continue
 assert pool[k][a]==pool[k]['dl40']
 y=paths[k,'svip-tuned']
 d={i:(j,n,l)for i,j,n,l in v}
 same=[(d[i][0]-j,d[i][1],d[i][2]) for i,j,n,l in y if i in d and n==1]
 out.append(dict(model=k[0],dataset=k[1],inputs=1,SVIP_rounds=len(y),SVIP_k1=sum(n==1 for i,j,n,l in y),DL_rounds=len(v),DL_k2=sum(n==2 for i,j,n,l in v),DL_k2_L_lt2=sum(n==2 and l<2 for i,j,n,l in v),aligned=sum(i in d for i,j,n,l in y),v1=len(same),v1_DLfewer=sum(q<0 for q,n,l in same),v1_equal=sum(q==0 for q,n,l in same),v1_DLmore=sum(q>0 for q,n,l in same),extra_tokens=sum(q for q,n,l in same)))
agg=[]
for m in ['9B','4B']:
 for task in ['all','MT','GSM','HE','8K','32K']:
  z=[r for r in out if r['model']==m and task in (r['dataset'],'all')]
  q=dict(model=m,dataset=task,**{k:sum(x[k]for x in z)for k in list(out[0])[2:]})
  if task=='all':assert q['inputs']==(224 if m=='9B' else 12)
  agg.append(q)
with open('../results/public/prior_starts.csv','w')as f:
 w=csv.DictWriter(f,fieldnames=agg[0]);w.writeheader();w.writerows(agg)
