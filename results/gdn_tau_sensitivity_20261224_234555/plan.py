"""Deterministically subsample previously exposed inputs. Check every paired block. No data downloads or GPU operations."""
from pathlib import Path
from collections import Counter,defaultdict
import csv,json,hashlib,subprocess,io,itertools,os
PACK=Path(__file__).resolve().parent
BASE="3d469c2c649abcedf51f02c653e73924dfcc5873"
MSGS='ecd77c29dbafdc1003add68f4a3ce886f0753717574249c305b686fb4e70597f'
from tau9_spec import ARMS,SD,TAUS,VALUES,REF,METHODS,PRICE,PINS
MODELS=('9B','4B')
SCOPES=('short','speed')
TASKS=('MT','GSM','HE','8K','32K')
COUNTS={'short':640,'speed':320}
NAMES={'MT':'MT-Bench','GSM':'GSM8K','HE':'HumanEval','8K':'SPEED-Bench 8K','32K':'SPEED-Bench 32K'}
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
def folder(root,scope):return root/(root.name+'_'+scope)
def order(s):return sha(('446|tau9|'+s).encode())
def original():
    p=PACK/'data/source_panel.csv'
    need(digest(p)=='def89b1c9f848d0386103965b8b5fa76c0a370fa9eb5674949ee180a68997aba','source panel')
    return csvread(p)
def units():
    src=original()
    cats=sorted({r['stratum'] for r in src if r['dataset']=='MT'},key=lambda x:order('cat|'+x))
    out=[]
    for d in TASKS:
        for i in range(2):
            sub=[r for r in src if r['gpu']==str(i) and r['dataset']==d]
            sub.sort(key=lambda r:order('panel|'+r['unit']))
            if d=='MT':
                chosen=[next(r for r in sub if r['stratum']==c) for c in cats[i::2]]
            elif d in TASKS[3:]:
                chosen=sum(([r for r in sub if r['stratum']==e][:2] for e in ['low','high']),[])
            else:chosen=sub[:4]
            need(len(chosen)==4,'stratum not covered')
            out+=chosen
    need(len(out)==len(set(r['unit'] for r in out))==len(set(r['fingerprint'] for r in out))==40,'sampling')
    need(len({r['stratum']for r in out if r['dataset']=='MT'})==8,'MT categories')
    return out
def schedule(panel):
    jobs=[];layout=(0,1,8,2,7,3,6,4,5)
    for scope in SCOPES:
        tasks=TASKS[:3] if scope=='short' else TASKS[3:]
        for gpu in '01':
            seq=0
            for mi,m in enumerate(MODELS):
                queue=defaultdict(list)
                for d in tasks:
                    cases=sorted([r for r in panel if r['dataset']==d and r['gpu']==gpu],key=lambda r:(r['stratum'] if scope=='speed' else '',order('queue|'+r['unit'])))
                    for it in range(2 if d=='MT' else 1):
                        for j,r in enumerate(cases):
                            # Forward/reverse within a pair. The mean position is 5 for
                            # every price on each GPU in each dataset, model and turn.
                            rot=(TASKS.index(d)*2+int(gpu)*2+it*4+j//2)%9
                            names=[SD[(rot+p)%9] for p in layout]
                            if (j+mi)%2:names.reverse()
                            queue[d].append((r,it+1,names))
                mixed=[]
                for t in range(max(map(len,queue.values()))):
                    k=(t+mi+int(gpu))%len(tasks)
                    for d in tasks[k:]+tasks[:k]:
                        if t<len(queue[d]):mixed.append(queue[d][t])
                for st in ('AR','SD'):
                    for r,turn,names in mixed:
                        for slot,arm in enumerate(['AR'] if st=='AR' else names,1):
                            seq+=1
                            jobs.append(dict(job_id=f'tau9-{scope}-{m}-g{gpu}-{seq:04d}',scope=scope,gpu=gpu,card_sequence=str(seq),model=m,stage=st,dataset=r['dataset'],unit=r['unit'],turn=str(turn),fold=r['fold'],stratum=r['stratum'],slot=str(slot),arm=arm,method=ARMS[arm],tau='' if arm=='AR' else f'{TAUS[arm]:.2f}',max_new_tokens='1024' if scope=='short' else '4096'))
            need(seq==COUNTS[scope]//2,'card volume')
    need(len(jobs)==len({r['job_id'] for r in jobs})==len({(r['model'],r['unit'],r['turn'],r['method']) for r in jobs})==960,'coverage')
    seen=set();slots=defaultdict(list);groups=defaultdict(list)
    for r in jobs:
        x=r['unit'],r['model'],r['arm']
        if r['turn']=='2':need(x in seen,'second turn before first')
        seen.add(x)
        if r['arm']=='AR':continue
        slots[r['gpu'],r['model'],r['dataset'],r['turn'],r['arm']].append(int(r['slot']))
        groups[r['gpu'],r['model'],r['unit'],r['turn']].append(r)
    need(len(groups)==96 and len(slots)==216,'group coverage')
    for v in groups.values():
        s=int(v[0]['card_sequence'])
        need(set(r['arm'] for r in v)==set(SD) and [int(r['card_sequence'])for r in v]==list(range(s,s+9)),'interleaving')
    need(all(len(a)==4 and sum(a)==20 for a in slots.values()),'order imbalance')
    return jobs
def verify():
    cases=units()
    need(csvbytes(cases)==(PACK/'panel.csv').read_bytes(),'panel mismatch')
    need(csvbytes(schedule(cases))==(PACK/'jobs.csv').read_bytes(),'schedule mismatch')
if __name__=='__main__':
    verify();print('PASS | 40 units x 2 models | 96 AR + 864 SD | 480 requests per GPU')
