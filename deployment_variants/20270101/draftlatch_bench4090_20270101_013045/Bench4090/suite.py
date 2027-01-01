"""Pilot scheduler. One independent TP1 process per card."""
import re
import csv, hashlib, io, json, math, os, subprocess, sys, fcntl, time
from pathlib import Path
from collections import Counter
HERE=Path(__file__).resolve().parent
PANEL='bench4090_single104_446_v1'
PLAN=HERE/'panel/manifest.csv'
DIGEST=hashlib.sha256(PLAN.read_bytes()).hexdigest()
CARDS={'0':'9B','1':'4B'}
SIZES={'RB':40,'LF':38,'AH':40}
STAGES={'00_qual':24,'01_pilot':708,'02_holdout':1416}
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

def check():
    rows=load(PLAN)
    need(len(rows)==len({r['sha256'] for r in rows})==len({r['id'] for r in rows})==354,'duplicate inputs')
    for name,mul in [('pilot',1),('holdout',2)]:
        group=[r for r in rows if r['split']==name]
        need(Counter(x['suite'] for x in group)=={t:n*mul for t,n in SIZES.items()},name)
        for t,z in [('RB',4),('LF',1),('AH',40)]:
            c=Counter(x['stratum'] for x in group if x['suite']==t)
            need(set(c.values())=={z*mul},'imbalanced panel')
    return rows

def order(r):
    return hashlib.sha256(('446|order|'+r['id']).encode()).hexdigest()

def schedule(ph,g):
    m=CARDS[g]
    if ph=='00_qual':
        docs=[dict(id=k,suite='probe',stratum='probe') for k in PROBES]
    else:
        docs=sorted([r for r in check() if r['split']==ph.split('_')[1]],key=order)
    arms=[]; counts=Counter()
    for r in docs:
        # Balance order within roles, and within holdout topics. One LF pilot input per topic.
        key=(r['suite'],r['stratum'] if r['suite']=='RB' or (r['suite']=='LF' and ph=='02_holdout') else '')
        arms.append([DL,SV] if (counts[key]+int(g))%2==0 else [SV,DL])
        counts[key]+=1
    out=[]
    for block in ('AR','PAIR'):
        for i,r in enumerate(docs):
            prefix=f"{ph}-{g}-{i:03d}-"
            for slot,a in enumerate(['ar'] if block=='AR' else arms[i],1):
                out.append(dict(job_id=prefix+a,phase=ph,model=m,gpu=g,sequence=str(len(out)+1),slot=str(slot),
                    source='bench',unit=r['id'],dataset=r['suite'],turn='1',stratum=r['stratum'],block=block,
                    cap='128' if ph=='00_qual' else '1024',actual_arm=a,arm=a,tau='0.40' if a==DL else '',
                    rep='0',ref_ar=prefix+'ar',mt_history='',role='probe' if ph=='00_qual' else ph.split('_')[1]))
    need(2*len(out)==STAGES[ph],'schedule size')
    return out

def audit(batch,meas,site,tag):
    need(len(batch)==len(meas),'missing receipts')
    db={}
    for r,x in zip(batch,meas):
        j=r['job_id']
        need(all(r[k]==x[k] for k in r) and j not in db and x['audit_ok']=='1',j)
        need(site['devices'][int(r['gpu'])]==x['uuid'] and x['run_tag']==tag,j)
        need(int(x['output_tokens'])>=1 and math.isfinite(float(x['seconds'])) and float(x['seconds'])>0,j)
        if r['phase']!='00_qual':
            need(0<=float(x['decode_seconds'])<=float(x['seconds']),j)
        db[j]=x
        ref=db[r['ref_ar']]
        need(x['ids_equal']=='1' and all(x[k]==ref[k] for k in ['input_sha256','output_sha256','output_tokens','decode_tokens','stop','model','gpu','unit']),j+' reference')

        if x["arm"]!='ar':
            n=int(x['rounds']);h=list(map(int,x['depth_hist'].split()))
            need(sum(h)==n and len(h)==15 and (x['arm']!=DL or h[0]==0),j+' bad histogram')
            need(int(x['proposed'])==sum(k*v for k,v in enumerate(h,1)),j+' proposal count')
            need((n>0)==(int(x["decode_tokens"])>0),j+' bad rounds')
        if int(x["decode_tokens"])>0:need(float(x["decode_seconds"])>0,j+' nonpositive time')
    for g,m in CARDS.items():
        group=[x for x in meas if x['gpu']==g]
        for d in set(q['dataset'] for q in group):
            counts=Counter(q['arm'] for q in group if q['dataset']==d and q['block']=='PAIR' and q['slot']=='1')
            need(counts[DL]==counts[SV]>0,'unbalanced pair order')
    need(len(db)==len(batch),'duplicate ids')

def run(root,score_only=False,pilot=False):
    import report
    site=json.loads((root/'site.json').read_text())
    hw=site['devices']
    need(sha(HERE/'SHA256SUMS')==site['package'],'package changed')
    if not score_only:need(devices()==hw,'changed devices')
    stamp=dict(panel=PANEL,plan=DIGEST,package=site['package'],site=sha(root/'site.json'),devices=hw,root=str(root))
    if score_only:need((root/'identity.json').exists(),'no identity')
    write(root/'identity.json',stamp);tag=sha(root/'identity.json')
    collected={}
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
            codes=[p.wait() for p in processes]
            need(not any(codes),f'{ph} failed {codes}, inspect logs and resume')
        finally:
            for p in processes:
                if p.poll() is None:os.killpg(p.pid,15)
        parts=[where/f'gpu{i}.done.csv' for i in CARDS]
        got=sum([load(p) for p in parts],[])
        audit(batch,got,site,tag);collected[ph]=got
        write(where/'audited.json',dict(receipts={p.name:sha(p) for p in parts},n=len(got),run_tag=tag))
        if ph!='00_qual':
            report.phase(root,ph,got,site)
        if not score_only:
            with (root/'events.jsonl').open('a') as h:
                print(json.dumps(dict(stage=ph,start=start,end=time.time(),rows=len(got))),file=h)
        print('Audited',ph,len(got),flush=True)
        if pilot and ph=='01_pilot':return
    write(root/'QUEUE_AUDITED.json',dict(n=sum(STAGES.values()),tag=tag,stages=STAGES))
    report.finish(root)
