"""Build and check the unmodified panels. No data downloads or GPU operations."""
from pathlib import Path
from collections import Counter,defaultdict
import csv,json,hashlib,subprocess,io,itertools,os
PACK=Path(__file__).resolve().parent
BASE="73d2a32b052be243b74d43c7265fc42e3d7f0c23"
MSGS='ecd77c29dbafdc1003add68f4a3ce886f0753717574249c305b686fb4e70597f'
ARMS={'AR':'ar','FULL40':'linearTau11','STATIC40':'linearStatic11','NOEXT40':'linear','NOLOCK40':'linno'}
SD=list(ARMS)[1:]
MODELS=('9B','4B')
SCOPES=('short','speed')
TASKS=('MT','GSM','HE','8K','32K')
COUNTS={'short':3840,'speed':320}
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
def read_repo(repo):
    files={}
    for name,(path,want) in rd(PACK/'sources.json').items():
        p=repo/path
        b=p.read_bytes() if p.is_file() else b''
        if sha(b)!=want:b=subprocess.check_output(['git','-C',str(repo),'show',BASE+':'+path])
        need(sha(b)==want,'pinned source mismatch '+path)
        files[name]=b
    return files
def units(files):
    short=list(csv.DictReader(io.StringIO(files['panel.csv'].decode())))
    panel=[]
    for r in short:
        panel.append(dict(dataset=r['dataset'],unit=r['unit'],gpu=r['gpu'],fold=r['fold'],stratum=r['category'],fingerprint=r['prompt_hash'],length=''))
    seen={}
    for r in csv.DictReader(io.StringIO(files['long/jobs_p2.csv'].decode())):
        item=dict(dataset=r['context'],unit=r['key'],gpu=r['gpu'],fold=r['fold'],stratum=r['entropy'],fingerprint=r['input_sha256'],length=r['input_tokens'])
        need(seen.setdefault(r['key'],item)==item,'long panel mismatch')
    panel.extend(seen.values())
    need(len(set(r['unit'] for r in panel))==len(panel)==352,'panel length')
    need(len(set(r['fingerprint'] for r in panel))==352,'duplicate digest')
    for d,n in zip(TASKS,(64,128,128,16,16)):
        for g in '01':
            subset=[r for r in panel if r['dataset']==d and r['gpu']==g]
            need(len(subset)==n//2,'GPU split')
            if d not in ('GSM','HE'):need(set(Counter(r['stratum'] for r in subset).values())=={4},'stratum size')
    return panel
def order(x):return sha(('446|'+x).encode())
def schedule(panel):
    # Balanced four-treatment Williams sequences, adjacent methods use the same input.
    jobs=[]
    for scope in SCOPES:
        for g in '01':
            seq=0
            for mi,m in enumerate(MODELS):
                mix=[]; queues=defaultdict(list)
                tasks=TASKS[:3] if scope=='short' else TASKS[3:]
                for di,d in enumerate(tasks):
                    chosen=sorted((r for r in panel if r['dataset']==d and r['gpu']==g),key=lambda r:order(m+'|'+r['unit']))
                    shifts=Counter()
                    for r in chosen:
                        for turn in ([1,2] if d=='MT' else [1]):
                            j=shifts[r['stratum']];shifts[r['stratum']]+=1
                            shift=(j+int(g)+mi+di)%4
                            if d=='MT':shift=(j//2+2*(turn-1)+int(g)+mi+di)%4
                            arms=[SD[(shift+x)%4] for x in (0,1,3,2)]
                            queues[d].append((r,turn,arms))
                n=len(queues[tasks[0]])
                for i in range(n):
                    off=(i+int(g)+mi)%len(tasks)
                    for d in tasks[off:]+tasks[:off]:mix.append(queues[d][i])
                for stage in ('AR','SD'):
                    for r,t,arms in mix:
                        for slot,arm in enumerate((['AR'] if stage=='AR' else arms),1):
                            seq+=1
                            jobs.append(dict(job_id=f'ab4-{scope}-{m}-g{g}-{seq:04d}',scope=scope,gpu=g,card_sequence=str(seq),model=m,stage=stage,dataset=r['dataset'],unit=r['unit'],turn=str(t),fold=r['fold'],stratum=r['stratum'],slot=str(slot),arm=arm,method=ARMS[arm],max_new_tokens='1024' if scope=='short' else '4096'))
            need(seq==COUNTS[scope]//2,'jobs/card')
    need(len(jobs)==len(set(r['job_id'] for r in jobs))==len(set((r['unit'],r['model'],r['turn'],r['arm']) for r in jobs))==4160,'duplicate or missing jobs')
    # Every position and every directed adjacency occurs equally within stratum.
    assigned=defaultdict(list);prior=set()
    for r in jobs:
        key=(r['unit'],r['model'],r['arm'])
        if r['turn']=='2':need(key in prior,'missing first turn')
        prior.add(key)
        if r['stage']=='SD':assigned[r['model'],r['gpu'],r['dataset'],r['stratum']].append(r['arm'])
    for a in assigned.values():
        blocks=[a[i:i+4] for i in range(0,len(a),4)]
        for i in range(4):need(Counter(x[i] for x in blocks)==Counter({name:len(blocks)//4 for name in SD}),'position imbalance')
        need(Counter(p for x in blocks for p in zip(x,x[1:]))==Counter({p:len(blocks)//4 for p in itertools.permutations(SD,2)}),'carryover imbalance')
    return jobs
def verify(repo):
    f=read_repo(repo);panel=units(f)
    need(csvbytes(panel)==(PACK/'panel.csv').read_bytes(),'panel mismatch')
    need(csvbytes(schedule(panel))==(PACK/'jobs.csv').read_bytes(),'queue mismatch')
    return f
def folder(root,scope):return root/(root.name+'_'+scope)
if __name__=='__main__':
    import sys
    verify(Path(sys.argv[1]).resolve())
    print("PASS | 352 units, 416 inputs/model, 5 arms, 4160 requests, 2080 per GPU")
