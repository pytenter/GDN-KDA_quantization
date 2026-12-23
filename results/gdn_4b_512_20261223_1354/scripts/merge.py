"""Combine immutable history and fresh records by disjoint keys. Never impute or substitute controls."""
from pathlib import Path
import csv,json,hashlib,gzip,shutil,math,statistics as st,collections,sys
from windows import root,read,save
prior=root/'data/history';p=root/'data/4B';out=root/'tables'
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
assert sha(prior/'requests.csv')=='9a0ede0a678b94752e57705c5018195dc9ecdb0176361a82ce523bf5d86fd956'
assert sha(prior/'equivalence.csv')=='bb555da4e4d0a1b1458a013581043a849f9d68f605d430a64b255c34a4b67a17'
control=list(read(p/'drift.csv'));cr=list(read(p/'requests_controls.csv'))
assert len(control)==len(cr)==len({z['job_id']for z in control})==24
assert [x['job_id']for x in cr]==[x['job_id']for x in read(root/'plan/controls_24.csv')]
old=list(read(prior/'requests.csv'));new=list(read(p/'requests_new.csv'))
assert len(old)==224 and len(new)==512 and len({(x['key'],x['method']) for x in old+new})==736
assert [x['job_id']for x in new]==[x['job_id']for x in read(root/'plan/jobs_512.csv')]
def index(x):return x['gpu'],x['key'],x['method']
lookup={index(x):x for x in old}
res={index(x):x for x in cr}
assert len(res)==24 and all(z['input_same']==z['output_equal']=='True'for z in control)
for z in control:
 a,b=lookup[index(z)],res[index(z)]
 assert a['output_sha256']==b['output_sha256'] and a['output_tokens']==b['output_tokens'] and a['stop']==b['stop']
 for m,k in [('decode','decode_seconds'),('e2e','seconds')]:
  assert abs(float(a[k])/float(b[k])-float(z[m+'_rate_ratio']))<1e-9
def patterns(f):
 d=collections.defaultdict(list)
 for r in read(f):
  x=r['device'],r['key'],r['method']
  if x in res:d[x].append((r['k'],r['L'],r['N']))
 return d
a,b=patterns(prior/'rounds.csv.gz'),patterns(p/'rounds_controls.csv.gz')
assert set(a)==set(b)==set(res)
for x in control:assert (a[index(x)]==b[index(x)])==(x['same_trajectory']=='True')
assert a==b,'control trajectory changed, investigate before combining'
def append(name):
 with gzip.open(p/(name+'.csv.gz'),'wt',newline='')as dest:
  header=None
  for file in (prior/(name+'.csv.gz'),p/(name+'_new.csv.gz')):
   with gzip.open(file,'rt',newline='')as f:
    h=f.readline()
    if header is None:header=h;dest.write(h)
    else:assert header.strip()==h.strip()
    shutil.copyfileobj(f,dest)
for f in ('packets','rounds'):append(f)
for name in ('requests','equivalence'):
 data=list(read(prior/(name+'.csv')))+list(read(p/(name+'_new.csv')))
 fields=list(dict.fromkeys(k for r in data for k in r))
 save(p/(name+'.csv'),[{k:x.get(k,'')for k in fields}for x in data])
summary=[];flags={}
for m in ['decode','e2e']:
 score=lambda x:math.log(float(x[m+'_rate_ratio']))
 groups=[('all',control)]
 for col in ['stage','method','gpu','context','entropy','key']:
  groups.extend((col+'-'+u,[r for r in control if r[col]==u])for u in sorted({x[col]for x in control}))
 cells=[('GPU'+d+'_'+l,[x for x in control if x['gpu']==d and x['context']==l])for d in '01' for l in ('8K','32K')]
 delta={}
 for tag,rs in groups+cells:
  z=list(map(score,rs));delta[tag]=st.mean(z)
  summary.append(dict(metric=m,group=tag,n=len(rs),mean_log=delta[tag],speed_delta_pct=100*math.expm1(delta[tag]),positive=sum(v>0 for v in z),trajectory_equal=sum(r['same_trajectory']=='True'for r in rs)))
 n=sum(v>0 for k,v in delta.items()if k.startswith('key-'))
 broad=delta['stage-pre']*delta['stage-post']>0 and (n>=7 or n<=1)
 alert={tag:delta[tag] for tag,rs in cells if abs(math.expm1(delta[tag]))>.02 and len({score(x)>0 for x in rs})==1}
 flags[m]=dict(broad=broad,cell_alert=alert,pooled_log=delta['all'],positive=n,threshold=max([abs(delta['all']) if broad else 0]+list(map(abs,alert.values()))))
save(out/'drift_summary.csv',summary)
(out/'drift.json').write_text(json.dumps(flags,indent=2))
print('PASS disjoint union 736, 24 separate controls. Drift flags',flags)
