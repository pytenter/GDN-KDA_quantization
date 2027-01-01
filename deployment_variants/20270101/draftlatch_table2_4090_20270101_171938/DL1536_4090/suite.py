"""Paired four-arm ablation scheduler. One independent TP1 process per card."""
import re
import csv, hashlib, io, json, math, os, subprocess, sys, fcntl, time
from pathlib import Path
from collections import Counter
HERE=Path(__file__).resolve().parent
PANEL='DL1536_4090_v1'
PLAN=HERE/'panel/manifest.csv'
DIGEST=hashlib.sha256(b''.join(p.read_bytes() for p in (PLAN,HERE/'data/speed8.csv',HERE/'data/reuse.csv'))).hexdigest()
CARDS={'0':'9B','1':'4B'}
SIZES={'RB':40,'AH':40}
STAGES={'00_qual':32,'01_short':1280,'02_speed8':256}
SD=('static5','stepwise','single104')
DL='single104'
PROBES=['probe-short','probe-stop','probe-role','probe-context']
def need(test,msg):
    if not test:raise ValueError(msg)
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def load(p):
    with open(p,encoding='utf-8-sig',newline='') as h:return list(csv.DictReader(h))
def write(p,b):
    if isinstance(b,dict):b=(json.dumps(b,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
    if p.exists():
        need(p.read_bytes()==b,'changed immutable file '+str(p));return
    temp=p.with_name(p.name+'.'+str(os.getpid())+'.tmp')
    with temp.open('xb') as f:f.write(b);f.flush();os.fsync(f.fileno())
    try:os.link(temp,p)
    finally:temp.unlink()
def tab(rows):
    out=io.StringIO();w=csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader();w.writerows(rows);return out.getvalue().encode()
def devices():
    rows=list(csv.reader(subprocess.check_output(['nvidia-smi','--query-gpu=index,name,uuid','--format=csv,noheader'],text=True).splitlines(),skipinitialspace=True))
    need(len(rows)==2 and {r[0].strip() for r in rows}=={'0','1'} and len({r[2] for r in rows})==2 and all(re.fullmatch('NVIDIA GeForce RTX 4090',r[1].strip()) for r in rows),'expected two non-D RTX 4090')
    return [r[2].strip() for r in sorted(rows)]

FIXES=tuple('fixed'+str(i) for i in range(1,16))
def check():
    rows=load(PLAN)
    need(len(rows)==len({r['sha256'] for r in rows})==len({r['id'] for r in rows})==240,'input reuse')
    for name,mul in [('pilot',1),('holdout',2)]:
        q=[r for r in rows if r['split']==name]
        need(Counter(x['suite'] for x in q)=={t:n*mul for t,n in SIZES.items()},name)
        roles=Counter(x['stratum'] for x in q if x['suite']=='RB')
        need(len(roles)==10 and set(roles.values())=={4*mul},'role imbalance')
        need(all(x['stratum']=='creative_writing' for x in q if x['suite']=='AH'),'not creative writing')
    return rows

def order(r):
    return hashlib.sha256(('446|order|'+r['id']).encode()).hexdigest()

def schedule(ph,g):
    m=CARDS[g]
    if ph=='00_qual':
        docs=[dict(id=k,suite='probe',stratum='probe') for k in PROBES]
    elif ph=='01_short':
        docs=sorted((r for r in check() if r['split']=='holdout'),key=order)
    elif ph=='02_speed8':
        docs=sorted([dict(id=r['unit'],suite='8K',stratum=r['stratum']) for r in load(HERE/'data/speed8.csv')],key=order)
    else:raise ValueError(ph)
    # Each pair of prompts in the same stratum gets a permutation and its reverse.
    arms=[];counts=Counter();done=Counter()
    for r in docs:
        d=r['suite'];key=(d,r['stratum']);h=counts[key];counts[key]+=1
        if h%2==0:
            idx=done[d]%3;done[d]+=1
            base=SD[idx:]+SD[:idx]
            arms.append(base[::-1] if int(g) else base)
        else:
            i=next(i for i in range(len(arms)-1,-1,-1) if (docs[i]['suite'],docs[i]['stratum'])==key)
            arms.append(arms[i][::-1])
    need(all(n%2==0 for n in counts.values()),'order balance')
    out=[]
    for block in ('AR','SD'):
        for i,r in enumerate(docs):
            prefix=f"{ph}-{g}-{i:03d}-"
            for slot,a in enumerate(['ar'] if block=='AR' else arms[i],1):
                out.append(dict(job_id=prefix+a,phase=ph,model=m,gpu=g,sequence=str(len(out)+1),slot=str(slot),
                    source={'00_qual':'probe','01_short':'bench','02_speed8':'speed'}[ph],unit=r['id'],dataset=r['suite'],turn='1',stratum=r['stratum'],block=block,
                    cap={'00_qual':'128','01_short':'1024','02_speed8':'4096'}[ph],actual_arm=a,arm=a,tau='0.40' if a in SD else '',
                    rep='0',ref_ar=prefix+'ar',mt_history='',role='probe' if ph=='00_qual' else 'abl'))
    need(2*len(out)==STAGES[ph],'schedule size')
    return out

def alljobs(qual=False):
    return [r for ph in STAGES if (ph=='00_qual')==qual for g in CARDS for r in schedule(ph,g)]

def decision_counts(arm,h):
    if arm=='static5':need(h[4]==sum(h),'Static-5 depth drift')
    if arm==DL:need(not h[0],'OLS depth below 2')
    return sum(v*(min(k,14) if arm=='stepwise' else min(k-1,13)) for k,v in enumerate(h,1))

def audit(batch,meas,site,tag):
    need(len(batch)==len(meas)==STAGES[batch[0]['phase']],'missing receipts')
    db={}
    for r,x in zip(batch,meas):
        j=r['job_id']
        need(all(r[k]==x[k] for k in r) and j not in db and x['audit_ok']=='1',j)
        need(site['devices'][int(r['gpu'])]==x['uuid'] and x['run_tag']==tag,j)
        nt=int(x['output_tokens']);dt=int(x['decode_tokens'])
        need(1<=nt<=int(r['cap']) and dt==nt-1 and x['stop'] in ('length','stop'),j)
        need(x['stop']!='length' or nt==int(r['cap']),j)
        sec,dec=float(x['seconds']),float(x['decode_seconds'])
        need(math.isfinite(sec) and sec>0 and 0<=dec<=sec and (not dt or dec>0),j)
        db[j]=x
        ref=db[r['ref_ar']]
        need(ref['arm']=='ar' and x['ids_equal']=='1' and all(x[k]==ref[k] for k in ['input_sha256','output_sha256','output_tokens','decode_tokens','stop','model','gpu','unit']),j+' reference')
        if x['arm']!='ar':
            n=int(x['rounds']);h=list(map(int,x['depth_hist'].split()))
            need(len(h)==15 and min(h)>=0 and sum(h)==n and (x['arm']!=DL or h[0]==0),j+' bad histogram')
            need(int(x['proposed'])==sum(k*v for k,v in enumerate(h,1)),j+' proposal count')
            need((n>0)==(dt>0) and 0<=int(x['accepted'])<=int(x['proposed']),j+' bad rounds')
            need(int(x['calls'])==decision_counts(r['arm'],h),j+' decision count')
            need(int(x['verifies'])>=n,j+' verification count')
    if batch[0]['phase']=='00_qual':
        for g in CARDS:
            need({x['stop'] for x in meas if x['gpu']==g}=={'stop','length'},'probe coverage')
    else:
        for g in CARDS:
            for d,st in set((q['dataset'],q['stratum']) for q in batch):
                z={(q['unit'],q['arm']):int(q['slot']) for q in meas if q['gpu']==g and q['dataset']==d and q['stratum']==st}
                for i,a in enumerate(SD):
                    for b in SD[i+1:]:
                        need(sum(z[u,a]<z[u,b] for u,v in z if v==a)*8==len(z),'unbalanced pair')
def run(root,score_only=False,qual_only=False):
    import report
    site=json.loads((root/'site.json').read_text())
    hw=site['devices']
    need(sha(HERE/'SHA256SUMS')==site['package'],'package changed')
    need(not (root/'INTERFERENCE.json').exists(),'co-tenant detected; review this run')
    if not score_only:need(devices()==hw,'changed devices')
    stamp=dict(panel=PANEL,plan=DIGEST,package=site['package'],site=sha(root/'site.json'),devices=hw,root=str(root))
    if score_only:need((root/'identity.json').exists(),'no identity')
    write(root/'identity.json',stamp);tag=sha(root/'identity.json')
    for ph in STAGES:
        where=root/ph
        if not score_only:where.mkdir(exist_ok=True)
        start=time.time()
        print(ph,'starting',time.ctime(),flush=True)
        batch=[];processes=[]
        try:
            for g in CARDS:
                sub=schedule(ph,g);batch+=sub
                part=where/('gpu'+g+'.csv');out=where/('gpu'+g+'.done.csv')
                if score_only:need(out.is_file() and part.is_file(),'incomplete stage')
                write(part,tab(sub))
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=hw[int(g)],DL_GPU=g,DL_UUID=hw[int(g)],DL_RUN_TAG=tag,
                         BENCH_SCORE_ONLY=str(int(score_only)),DL_PHASE=ph,DL_ROOT=str(root),DL_SITE=str(root/'site.json'),DL_JOBS=str(part),DL_RESULTS=str(out))
                processes.append(subprocess.Popen([sys.executable,'-B',str(HERE/'worker.py')],env=env,start_new_session=True))
            while any(p.poll() is None for p in processes):
                if not score_only:need(not (root/'INTERFERENCE.json').exists(),'co-tenant detected; review this run')
                if any(p.poll() not in (0,None) for p in processes):
                    raise RuntimeError('worker failed. Inspect '+str(root/'logs')+' then resume this run')
                time.sleep(1)
            codes=[p.wait() for p in processes]
            need(not any(codes),f'{ph} failed {codes}, inspect logs and resume')
        finally:
            for p in processes:
                if p.poll() is None:os.killpg(p.pid,15)
        parts=[where/f'gpu{i}.done.csv' for i in CARDS]
        got=sum([load(p) for p in parts],[])
        audit(batch,got,site,tag)
        write(where/'audited.json',dict(receipts={p.name:sha(p) for p in parts},n=len(got),run_tag=tag))
        if not score_only:
            with (root/'events.jsonl').open('a') as h:
                print(json.dumps(dict(stage=ph,start=start,end=time.time(),rows=len(got))),file=h)
        print('Audited',ph,len(got),flush=True)
        if qual_only and ph=='00_qual':return
    write(root/'QUEUE_AUDITED.json',dict(formal=1536,qual=32,tag=tag,stages=STAGES))
    if not score_only:return
    report.finish(root)
