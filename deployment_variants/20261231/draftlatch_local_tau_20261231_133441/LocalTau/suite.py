import argparse, csv, hashlib, io, json, math, os, re, subprocess, sys
from pathlib import Path
from collections import Counter, defaultdict
HERE=Path(__file__).resolve().parent
from grid import BLOCKS,TAUS,REF
PANEL=os.getenv('FINE_PANEL','fast')
DIGESTS={'fast': 'db67fdea3182f4b0f012c74d8944780a7239fd0d81c6d00b5ac4b0ecb265cc3d', 'full': '9615182503c5e3eacecc22392c474d7ef1df9ccade2d8ce0bc0a845b760db205'}
if PANEL not in DIGESTS:raise ValueError('FINE_PANEL must be fast or full')
DIGEST=DIGESTS[PANEL]
STAGES={'07_tau':3712 if PANEL=='fast' else 7168,'09_retest':1024}
TOTAL=sum(STAGES.values())
SCREEN_IDS=set((HERE/'data/fast_ids.txt').read_text().splitlines())
def in_screen(r):return PANEL=='full' or r['unit'] in SCREEN_IDS
def qualify(ph,q,shortlist=None):
    if ph=='00_qual':
        from worker import qual
        return qual('0')+qual('1')
    if ph=='07_tau':return [dict(x,actual_arm=x['arm'])for x in q]
    need(ph=='09_retest' and len(shortlist)==3 and len(set(shortlist))==3 and set(shortlist)<=set(TAUS)-{REF},'wrong shortlist')
    # New, single four-arm group. A balanced Latin square per card, task, model and turn.
    arms=[REF,*shortlist];seq=Counter();idx=Counter();out=[]
    for x in q:
        if x['arm']!='ar':continue
        g=x['gpu'];m=x['model']
        k=(g,m,x['dataset'],x['turn'])
        offset=(int(g)+2*int(m=='4B')+idx[k])%4;idx[k]+=1
        for pos in (0,1,3,2):
            t=arms[(pos+offset)%4];seq[g]+=1
            out.append(dict(x,job_id=f'R{len(out)+1:05d}',phase=ph,block='R',role='tau_retest',sequence=str(seq[g]),
                       arm='single104',actual_arm='single104',tau=t,rep='0'))
    need(len(out)==1024 and seq=={'0':512,'1':512},'bad retest schedule')
    return out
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
def identity(r):return tuple(r[k] for k in ('gpu','model','dataset','unit','turn','stratum','cap','source'))
def check():
    f=HERE/(PANEL+'.csv');need(sha(f)==DIGEST,'plan changed')
    rows=load(f);need(Counter(x['phase'] for x in rows)=={'07_tau':STAGES['07_tau']},'stage counts')
    ids={};counts=Counter();arms=defaultdict(list)
    protected={(x['dataset'],x['unit'])for x in load(HERE/'data/main_ids.csv')}
    dev={x['unit']:x for n in ['devs','dev'] for x in load(HERE/'data'/(n+'.csv'))}
    need(len(protected)==384 and len(dev)==112 and not any((x['dataset'],u) in protected for u,x in dev.items()),'split leakage')
    need(len(TAUS)==25 and all(len(v)==9 for v in BLOCKS.values()) and set(sum(BLOCKS.values(),[]))==set(TAUS),'grid')
    need(len(SCREEN_IDS)==56 and SCREEN_IDS<=set(dev),'fast panel')
    screening=[dev[u] for u in SCREEN_IDS]
    need(Counter(x['category'] for x in screening if x['dataset']=='MT')==Counter({x['category']:1 for x in dev.values()if x['dataset']=='MT'}),'MT strata')
    for g in '01':
        need(Counter(x['dataset'] for x in screening if x['gpu']==g)=={'MT':4,'GSM':8,'HE':8,'8K':4,'32K':4},'subset balance')
        for d in ('8K','32K'):
            need(Counter(x['stratum'] for x in screening if x['gpu']==g and x['dataset']==d)=={'high':2,'low':2},'SPEED strata')
    for r in rows:
        g,j,a,b=r['gpu'],r['job_id'],r['arm'],r['block']
        counts[g]+=1
        need(j not in ids and g in '01' and int(r['sequence'])==counts[g] and r['role']=='tau_dev',j+' identity')
        ids[j]=r
        ref=ids[r['ref_ar']]
        need(identity(r)==identity(ref) and ref['arm']=='ar',j+' AR mismatch')
        if r['turn']=='2':
            h=ids[r['mt_history']]
            need(h['dataset']=='MT' and h['turn']=='1' and h['arm']=='ar' and identity(dict(h,turn='2'))==identity(r),j+' MT')
        else:need(r['turn']=='1' and not r['mt_history'],'invalid turn')
        if a=='ar': need(b=='AR' and not r['tau'] and r['rep']=='0' and j==r['ref_ar'],'AR')
        else:need(a=='single104' and b in BLOCKS and r['tau'] in BLOCKS[b] and r['rep'] in ('0','1'),'unplanned method')
        arms[identity(r)].append((b,r['tau'],r['rep']))
    need(counts=={g:STAGES['07_tau']//2 for g in '01'} and len(arms)==256,'coverage')
    for ident,series in arms.items():
        g,m,d,u,t,h,cap,src=ident
        need(dev[u]['dataset']==d and dev[u]['gpu']==g and m in ('9B','4B'),'dev IDs')
        need((cap,src)==(('4096','dev_speed') if d in ('8K','32K') else ('1024','dev_short')),'protocol')
        active=PANEL=='full' or u in SCREEN_IDS
        need(len(series)==(28 if active else 1) and series[0]==('AR','','0'),'per position count')
        if active:
            for b,ts in BLOCKS.items():
                x=[v for k,v,r in series if k==b and r=='0']
                need(len(x)==9 and set(x)==set(ts),'grid coverage')
    for m in ('9B','4B'):
        for g in '01':
            a=[x for x in rows if x['gpu']==g and x['model']==m and x['arm']=='ar']
            need(Counter(x['dataset']for x in a)=={'MT':16,'HE':16,'GSM':16,'8K':8,'32K':8},'card coverage')
            need(len({x['unit']for x in a})==56,'card units')
    return rows

def resolved(row,lock):return row['arm']
def audit(batch,got,known,hardware,tag):
    need(len(got)==len(batch),'incomplete stage')
    first={(identity(r),r['tau']):r for r in known.values()if r['arm']=='single104'}
    lengths={(x['model'],x['unit'],x['turn']):x['input_tokens'] for x in load(HERE/'data/lengths.csv')}
    db={r['job_id']:r for r in got}
    need(len(db)==len(got),'duplicate receipt')
    for r in batch:
        j=r['job_id'];y=db[j];g=r['gpu']
        need(all(y[k]==v for k,v in r.items()),j+' key')
        need(y['uuid']==hardware[int(g)] and y['run_tag']==tag and y['audit_ok']=='1',j+' device, run or audit')
        for k in ('input_sha256','output_sha256','receipt_sha256'):
            need(re.fullmatch('[a-f0-9]{64}',y[k]),j+' missing digest')
        need(0<int(y['output_tokens'])<=int(r['cap']) and bool(y['stop']),j+' output')
        if r['phase'] not in ('00_qual','08_quality'):
            need(y['input_tokens']==lengths[r['model'],r['unit'],r['turn']],j+' dev input changed')
            t=float(y['decode_seconds']);w=float(y['seconds'])
            need(0<t<=w and math.isfinite(w) and 0<int(y['decode_tokens'])<=int(y['output_tokens']),j+' timing')
        if j!=r['ref_ar']:
            ref=known[r['ref_ar']]
            if r['phase'] in STAGES:
                need(y['decode_tokens']==ref['decode_tokens'] and y['ref_ar']==ref['job_id'],'unpaired decode')
                if (identity(r),r['tau']) in first:
                    prev=first[(identity(r),r['tau'])]
                    need(all(y[k]==prev[k] for k in ['rounds','calls','accepted','proposed','depth_hist','verifies']),j+' nonrepeatable trajectory summary') 
                else:first[(identity(r),r['tau'])]=y
            need(y['input_sha256']==ref['input_sha256'],j+' input')
            need(all(y[k]==ref[k] for k in ('output_sha256','output_tokens','stop')) and y['ids_equal']=='1',j+' aligned token check')
        if r['mt_history']:need(y['history_sha256']==known[r['mt_history']]['output_sha256'],j+' AR turn 1')
        known[j]=y
def devices():
    rows=list(csv.reader(subprocess.check_output(['nvidia-smi','--query-gpu=index,name,uuid','--format=csv,noheader'],text=True).splitlines(),skipinitialspace=True))
    need(len(rows)==2 and len({r[2] for r in rows})==2 and all(re.fullmatch('NVIDIA GeForce RTX 4090',r[1].strip()) for r in rows),'expected two non-D RTX 4090')
    return [r[2].strip() for r in sorted(rows)]
def run(q,root,worker,manifest):
    import fcntl
    need(worker.is_file() and manifest.is_file(),'missing packaged worker or site seal')
    root.mkdir(exist_ok=True,parents=True,mode=0o700)
    mutex=(root/'.coordinator').open('a');fcntl.flock(mutex,fcntl.LOCK_EX|fcntl.LOCK_NB)
    hardware=devices()
    stamp=dict(panel=PANEL,plan=DIGEST,coordinator=sha(__file__),worker=sha(worker),site=sha(manifest),devices=hardware,root=str(root))
    write(root/'identity.json',stamp);tag=sha(root/'identity.json')
    known={};shortlist=None
    from report import lock_selection
    import datetime
    for ph in ['00_qual',*STAGES]:
        clock=datetime.datetime.now(datetime.timezone.utc)
        print(clock.isoformat(),ph,flush=True)
        where=root/ph;where.mkdir(exist_ok=True)
        batch=qualify(ph,q,shortlist)
        todo=[]
        for i in range(2):
            sub=[r for r in batch if r['gpu']==str(i)]
            part=where/f'gpu{i}.csv';out=where/f'gpu{i}.done.csv'
            write(part,tab(sub))
            todo.append((i,part,out))
        if todo:
            need(devices()==hardware and sha(worker)==stamp['worker'] and sha(manifest)==stamp['site'],'identity drift')
            print('Starting',ph,len(batch),flush=True)
            processes=[]
            try:
                for i,part,out in todo:
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES=hardware[i],DL_GPU=str(i),DL_UUID=hardware[i],DL_RUN_TAG=tag,
                             DL_PHASE=ph,DL_ROOT=str(root),DL_SITE=str(manifest),DL_JOBS=str(part),DL_RESULTS=str(out))
                    processes.append(subprocess.Popen([sys.executable,'-B',str(worker)],env=env,start_new_session=True))
                codes=[p.wait() for p in processes]
                need(not any(codes),f'{ph} worker exit {codes}, inspect logs and resume')
            finally:
                for p in processes:
                    if p.poll() is None:os.killpg(p.pid,15)
        outs=[where/f'gpu{i}.done.csv' for i in range(2)]
        got=sum((load(f) for f in outs),[])
        audit(batch,got,{} if ph=='00_qual' else known,hardware,tag)
        hashes={f.name:sha(f) for f in outs}
        write(where/'audited.json',dict(receipts=hashes,n=len(batch),run_tag=tag))
        if ph=='07_tau':
            shortlist=lock_selection(root,got,tag)
            print('Locked top three plus',REF,shortlist,flush=True)
        with (root/'events.jsonl').open('a') as log:
            print(json.dumps(dict(stage=ph,started=clock.isoformat(),finished=datetime.datetime.now(datetime.timezone.utc).isoformat(),checked=len(known))),file=log)
        print('Checked',ph,len(known),'/',TOTAL,flush=True)
    need(len(known)==TOTAL,'incomplete')
    write(root/'QUEUE_AUDITED.json',dict(n=len(known),run_tag=tag,stages=STAGES,selection=sha(root/'shortlist.json')))
    print('Queue audit passed. Independently validate private raw traces and tables.')
