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

from runtime.GDN_TAU40_CrossTask.prepare import ARMS,BANDS,MODELS,PINS,band,sd_for
BASE='d119e508256798cd6f01c05acb8aa733e58b8501'
SCHEMA='speed-holdout-446-v1'
STRATA=tuple('Q'+str(k) for k in range(1,5))
def order(key):return sha(('446|'+SCHEMA+'|'+key).encode())
def slot(d,j):
    return dict(unit=f'ho-{BANDS[d]}-{j:02d}',dataset=d,gpu=str(j%2),stratum=STRATA[j//8])
def panel():
    return [slot(d,j) for d in BANDS for j in range(32)]
def jobs():
    result=[]
    for i in ('0','1'):
        for m in MODELS:
            ordered=sorted([x for x in panel() if x['gpu']==i],key=lambda x:order('prompt|'+i+m+x['unit']))
            ranks=Counter()
            for st in ('AR','SD'):
                for x in ordered:
                    d=x['dataset'];g=BANDS[d];block=m+i+d+x['stratum']
                    if st=='AR':steps=[0]
                    else:
                        # Each arm's mean position is 4 in each card x model x length stratum.
                        n=ranks[block];ranks[block]+=1
                        offset=(int(order('arm|'+block)[:8],16)+3*(n//2))%7
                        steps=[1+(p+offset)%7 for p in [0,1,6,2,5,3,4]]
                        if n%2:steps.reverse()
                    for pos,a in enumerate(steps,1):
                        j=dict(job_id=f'H{len(result)+1:04d}',**x,model=m,turn='1',stage=st,arm=ARMS[a],
                               method=(['ar']+sd_for(m,g))[a],position=str(pos if a else 0),max_new_tokens='4096')
                        result.append(j)
    return result
def validate(queue):
    need(queue==jobs() and len(queue)==1024 and len({r['job_id']for r in queue})==1024,'queue drift')
    c=Counter((x['gpu'],x['model'],x['unit'],x['arm'])for x in queue)
    need(set(c.values())=={1},'duplicate measurement')
    for m,i,d,q in itertools.product(MODELS,'01',BANDS,STRATA):
        l=[x for x in queue if (x['model'],x['gpu'],x['dataset'],x['stratum'])==(m,i,d,q)]
        need(len(l)==32 and len(set(x['unit'] for x in l))==4,'coverage')
        for a in ARMS:
            v=[int(x['position']) for x in l if x['arm']==a]
            need(len(v)==4 and sum(v)==(0 if a=='AR' else 16),'order')
def verify():
    need(__debug__,'no -O')
    for s in (PACK/'CHECKSUMS.sha256').read_text().splitlines():
        h,k=s.split('  ',1);need(digest(PACK/k)==h,k)
    validate(csvread(PACK/'jobs.csv'))
    tab=csvread(PACK/'data/fixed_dev.csv')
    for m,g in itertools.product(MODELS,BANDS.values()):
        a=[x for x in tab if (x['model'],x['band'])==(m,g)]
        need(sorted(int(x['k']) for x in a)==list(range(1,16)) and all(int(x['n'])==16 for x in a),'fixed development sweep')
        best=max(a,key=lambda x:float(x['tokens'])/float(x['seconds']))
        need('fixed'+best['k']==sd_for(m,g)[0],'fixed depth')
    need(len((PACK/'data/history.txt').read_text().splitlines())==896,'archived exclusions')
if __name__=='__main__':
    print('64 prompts x 2 models x 8 arms = 1024 requests')
    validate(jobs())
