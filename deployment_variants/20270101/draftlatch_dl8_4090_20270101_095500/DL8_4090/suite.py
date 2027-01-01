"""Development sweep and holdout scheduler. One independent TP1 process per card."""
import re
import csv, hashlib, io, json, math, os, subprocess, sys, fcntl, time
from pathlib import Path
from collections import Counter
HERE=Path(__file__).resolve().parent
PANEL='dl8_4090_rb_ah_446_v1'
PLAN=HERE/'panel/manifest.csv'
DIGEST=hashlib.sha256(PLAN.read_bytes()).hexdigest()
CARDS={'0':'9B','1':'4B'}
SIZES={'RB':40,'AH':40}
STAGES={'00_qual':176,'01_dev':2560,'02_holdout':2560}
SV='svip-tuned'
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
    need(len(rows)==2 and len({r[2] for r in rows})==2 and all(re.fullmatch('NVIDIA GeForce RTX 4090',r[1].strip()) for r in rows),'expected two non-D RTX 4090')
    return [r[2].strip() for r in sorted(rows)]

FIXES=tuple('fixed'+str(i) for i in range(1,16))
OTHER=('dv','specpp',SV,'owo','ucbspec',DL)
BEST='fixed_dev'
EVAL=('ar',BEST)+OTHER
DISPLAY=dict(zip(EVAL,('Aligned AR','Best Fixed','Draft & Verify','SpecDec++','SVIP','OWO','BanditSpec-15','DraftLatch')))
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

def schedule(ph,g,choices=None):
    m=CARDS[g]
    if ph=='00_qual':
        docs=[dict(id=k,suite='probe',stratum='probe') for k in PROBES]
        methods=FIXES+OTHER
    else:
        split={'01_dev':'pilot','02_holdout':'holdout'}[ph]
        docs=sorted([r for r in check() if r['split']==split],key=order)
        methods=FIXES if ph=='01_dev' else (BEST,)+OTHER
    # Every pair is run in opposite order within its stratum. Rotate across pairs.
    # Reverse the entire order on the second GPU. No method sees another's history.
    arms=[];counts=Counter()
    groups=sorted(set(r['stratum'] for r in docs if r['suite']=='RB'))
    for r in docs:
        d=r['suite'];key=(d,r['stratum'])
        h=counts[key];counts[key]+=1
        off=(groups.index(r['stratum'])*(2 if ph=='01_dev' else 4)) if d=='RB' else 0
        base=sorted(methods,key=lambda x:hashlib.sha256(('446|'+ph+'|'+d+'|'+x).encode()).digest())
        i=(h//2+off)%len(base)
        base=base[i:]+base[:i]
        arms.append(base[::-1] if (h+int(g))%2 else base)
    out=[]
    for block in ('AR','SD'):
        for i,r in enumerate(docs):
            prefix=f"{ph}-{g}-{i:03d}-"
            for slot,a in enumerate(['ar'] if block=='AR' else arms[i],1):
                actual=a
                if a==BEST:
                    depth=choices[m+'/'+r['suite']]
                    need(type(depth) is int and 1<=depth<=15,'no frozen depth')
                    actual='fixed'+str(depth)
                out.append(dict(job_id=prefix+actual,phase=ph,model=m,gpu=g,sequence=str(len(out)+1),slot=str(slot),
                    source='bench',unit=r['id'],dataset=r['suite'],turn='1',stratum=r['stratum'],block=block,
                    cap='128' if ph=='00_qual' else '1024',actual_arm=actual,arm=a,tau='0.40' if a==DL else '',
                    rep='0',ref_ar=prefix+'ar',mt_history='',role={'00_qual':'probe','01_dev':'dev','02_holdout':'holdout'}[ph]))
    need(2*len(out)==STAGES[ph],'schedule size')
    return out

def select(rows):
    out={};grid=[]
    for m in CARDS.values():
        for d in SIZES:
            values=[]
            for k,a in enumerate(FIXES,1):
                part=[q for q in rows if q['model']==m and q['dataset']==d and q['arm']==a]
                need(len(part)==len({q['unit'] for q in part})==40 and all(q['phase']=='01_dev' for q in part),'bad dev set')
                nt=sum(int(x['decode_tokens']) for x in part)
                sec=math.fsum(float(x['decode_seconds']) for x in part)
                need(nt>0 and math.isfinite(sec) and sec>0,'dev timing')
                values.append(nt/sec)
                grid.append(dict(model=m,dataset=d,k=k,n=len(part),decode_tokens=nt,decode_seconds=sec,tps=nt/sec))
            best=values.index(max(values))+1
            out[m+'/'+d]=best
            for row in grid[-15:]:row['selected']=int(row['k']==best)
    return out,grid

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
            if x['actual_arm'] in FIXES:
                need(h[FIXES.index(x['actual_arm'])]==n and int(x['calls'])==0,j+' fixed drift')
    if batch[0]['phase']=='02_holdout':
        for m in CARDS.values():
            for d in SIZES:
                z={(q['unit'],q['arm']):int(q['slot']) for q in meas if q['model']==m and q['dataset']==d}
                for a in OTHER[:-1]+(BEST,):
                    need(sum(z[u,DL]<z[u,a] for u,b in z if b==DL)==40,'unbalanced order')

def run(root,score_only=False,dev=False):
    import report
    site=json.loads((root/'site.json').read_text())
    hw=site['devices']
    need(sha(HERE/'SHA256SUMS')==site['package'],'package changed')
    if not score_only:need(devices()==hw,'changed devices')
    stamp=dict(panel=PANEL,plan=DIGEST,package=site['package'],site=sha(root/'site.json'),devices=hw,root=str(root))
    if score_only:need((root/'identity.json').exists(),'no identity')
    write(root/'identity.json',stamp);tag=sha(root/'identity.json')
    choices=None
    for ph in STAGES:
        if ph=='02_holdout':
            selection=sha(root/'selection.json')
            need(choices==json.loads((root/'selection.json').read_text())['choices'],'selection mismatch')
        where=root/ph
        if not score_only:where.mkdir(exist_ok=True)
        start=time.time()
        print(ph,'starting',time.ctime(),flush=True)
        batch=[];processes=[]
        try:
            for g in CARDS:
                sub=schedule(ph,g,choices);batch+=sub
                part=where/('gpu'+g+'.csv');out=where/('gpu'+g+'.done.csv')
                if score_only:need(out.is_file() and part.is_file(),'incomplete stage')
                write(part,tab(sub))
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=hw[int(g)],DL_GPU=g,DL_UUID=hw[int(g)],DL_RUN_TAG=tag,
                         BENCH_SCORE_ONLY=str(int(score_only)),DL_PHASE=ph,DL_ROOT=str(root),DL_SITE=str(root/'site.json'),DL_JOBS=str(part),DL_RESULTS=str(out))
                processes.append(subprocess.Popen([sys.executable,'-B',str(HERE/'worker.py')],env=env,start_new_session=True))
            while any(p.poll() is None for p in processes):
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
        if ph=='01_dev':
            choices,grid=select(got)
            lock=dict(choices=choices,dev_audit=sha(where/'audited.json'),grid=hashlib.sha256(tab(grid)).hexdigest(),tag=tag)
            write(root/'dev_grid.csv',tab(grid))
            write(root/'selection.json',lock)
            print('LOCKED Best Fixed',choices,flush=True)
        if ph=='02_holdout':
            need(choices and sha(root/'selection.json')==selection,'selection changed')
            report.publish(root,site,choices,grid,got)
        if not score_only:
            with (root/'events.jsonl').open('a') as h:
                print(json.dumps(dict(stage=ph,start=start,end=time.time(),rows=len(got))),file=h)
        print('Audited',ph,len(got),flush=True)
        if dev and ph=='01_dev':return
    write(root/'QUEUE_AUDITED.json',dict(n=sum(STAGES.values()),tag=tag,stages=STAGES))
    report.finish(root)
