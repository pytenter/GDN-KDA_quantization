"""Precommitted panel layout, shared between independent review and the launcher."""
from pathlib import Path
from collections import Counter,defaultdict
import csv,json,hashlib,subprocess,io,itertools,os
PACK=Path(__file__).resolve().parent
def need(ok,msg):
    if not ok:raise ValueError(msg)
def sha(b):return hashlib.sha256(b).hexdigest()
def digest(p):return sha(Path(p).read_bytes())
def rd(p):return json.loads(Path(p).read_bytes())
def raw(x):return (json.dumps(x,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
def csvread(p):
    with Path(p).open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def csvbytes(rows):
    f=io.StringIO()
    w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader();w.writerows(rows)
    return f.getvalue().encode()
def put(p,b):
    p=Path(p);p.parent.mkdir(exist_ok=True,parents=True)
    if not isinstance(b,bytes):b=raw(b)
    if p.exists():
        need(p.read_bytes()==b,'refusing to replace '+str(p));return
    tmp=p.with_name(p.name+'.tmp.'+str(os.getpid()))
    with tmp.open('xb') as f:f.write(b)
    try:os.link(tmp,p)
    finally:tmp.unlink(missing_ok=True)

from runtime.GDN_TAU40_CrossTask.prepare import MODELS,ARMS,PINS,FIXED,name,band,key_for,BANDS
from runtime.code.window_policy import PROTOCOL
BASE='d212a163265c71e4757d1772ff93dac642b896c9'
SCHEMA='speed-holdout-446-v1'
SCOPES={'short':(1024,6912),'speed':(4096,1152)}
STATS=dict(seed=446,bootstrap=50000,unit='question / MT dialogue',strata='task x GPU, MT category or SPEED length quartile within GPU',primary='TAU40/Best Fixed decode, 10 simultaneous two-sided 99.5% percentile intervals. All remaining intervals descriptive 95%.')
STRATA=tuple('Q'+str(k) for k in range(1,5))
def order(key):return sha(('446|'+SCHEMA+'|'+key).encode())
def slot(d,j):return dict(unit=f'ho-{BANDS[d]}-{j:02d}',dataset=d,gpu=str(j%2),stratum=STRATA[j//8])
def rank(tag):return sha(('formal9|446|'+tag).encode())
def panel(scope):
 if scope=='short':
  return [dict(dataset=x['dataset'],unit=x['unit'],gpu=x['gpu'],fold=x['fold'],stratum=x['category'],fingerprint=x['prompt_hash'],length='')for x in csvread(PACK/'data/short.csv')]
 need(scope=='speed','scope')
 return [dict(dataset=x['dataset'],unit=x['unit'],gpu=x['gpu'],fold='-1',stratum=x['stratum'],fingerprint='',length=x['length'])for x in csvread(PACK/'data/speed.csv')]
def jobs(scope=None):
 if scope is None:return jobs('short')+jobs('speed')
 cap,total=SCOPES[scope]
 result=[]
 for g,m in itertools.product('01',MODELS):
  items=sorted((x for x in panel(scope) if x['gpu']==g),key=lambda x:rank(m+'|'+g+'|'+x['unit']))
  for stage in ('AR','SD'):
   index=Counter()
   for x in items:
    u=x['unit'];d=x['dataset'];h=x['stratum']
    for t in ('12' if d=='MT' else '1'):
     i=index[d,h];index[d,h]+=1
     # Even Williams square, reverse pairs inside a quartile. Across each GPU
     # and task, every speculative arm occupies every position equally often.
     offset=(int(rank(m+g+d)[:8],16)+i//2+4*(i%2)+(2*(int(h[1])-1) if scope=='speed' else 0))%8
     arms=['fixed'+str(FIXED[m][d]),*ARMS[2:]]
     seq=['ar'] if stage=='AR' else [arms[(p+offset)%8] for p in (0,1,7,2,6,3,5,4)]
     for k,a in enumerate(seq,1):
      result.append(dict(job_id=('T' if scope=='short' else 'L')+f'{len(result)+1:04d}',unit=u,dataset=d,gpu=g,stratum=h,model=m,turn=t,stage=stage,method=a,position=str(0 if a=='ar' else k),max_new_tokens=str(cap)))
 need(len(result)==total,'count')
 return result
def validate(q):
 need(len(q)==len({x['job_id']for x in q})==8064 and q==jobs(),'queue changed')
 seen=defaultdict(set);stat=Counter();meanpos=Counter();sums=Counter()
 for x in q:
  m,g,u,a,t,d=(x[k] for k in ('model','gpu','unit','method','turn','dataset'))
  c=seen[m,u,t];b=name(a);k=int(x['position'])
  need(b not in c and b in ARMS and (b=='ar' or 'ar' in c),'pairing')
  if t=='2':need(d=='MT' and 'ar' in seen[m,u,'1'],'MT history')
  c.add(b);stat[m,g,d,b,k]+=1
  if b!='ar':
   key=m,g,d,x['stratum'],b
   meanpos[key]+=k;sums[key]+=1
 need(len(seen)==896 and all(v==set(ARMS)for v in seen.values()),'incomplete input')
 for m,g,d,b,k in itertools.product(MODELS,'01',FIXED['9B'],ARMS[1:],range(1,9)):
  need(stat[m,g,d,b,k]==(2 if d in BANDS else 8),'position balance')
 need(all(2*v==9*sums[k] for k,v in meanpos.items()),'stratified order')
 need(Counter(x['gpu']for x in q)=={'0':4032,'1':4032},'device split')
def verify():
 need(__debug__,'disable -O')
 subprocess.run(['sha256sum','--quiet','-c','CHECKSUMS.sha256'],cwd=PACK,check=True)
 validate(csvread(PACK/'jobs.csv'))
 for m in MODELS:
  for d,k in FIXED[m].items():
   if d in BANDS:
    rows=[x for x in csvread(PACK/'data/fixed_dev.csv') if x['model']==m and x['band']==BANDS[d]]
    clock='seconds'
   else:
    rows=[x for x in csvread(PACK/'data/short_fixed.csv') if x['model']==m and x['dataset']==d]
    clock='decode_seconds'
   need(sorted(int(x['k'])for x in rows)==list(range(1,16)) and int(max(rows,key=lambda x:float(x['tokens'])/float(x[clock]))['k'])==k,'frozen depth')
if __name__=='__main__':
 verify()
 print('7,168 main + 896 supplementary = 8,064 requests. GPU 0 / 1: 4032 each. No inference.')
