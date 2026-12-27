"""Paired capacity search and frozen GSM8K measurement queue. Invoked only by the archive gate."""
import os,time,sys,contextlib,subprocess,shutil,uuid,socket,concurrent.futures,threading
import importlib,logic_d
importlib.reload(logic_d)
from logic_d import *
import make_overlay
HOME=Path(__file__).resolve().parents[1]
RAW=HOME/'raw';OPS=HOME/'ops';OUT=HOME/'reports'
MODELS=('9B','4B')
SITE=os.environ.get('D_SITE')
ASSIGNED={'sh':'9B','local':'4B'}
KGRID=[1,3,5,7,9,11,13,15]
GRID=[1,2,4,8,13]
ALL=list(range(1,16))
def event(code,**kw):
    with (OPS/'events.jsonl').open('ab') as f:f.write(canonical(dict(step=code,time=time.time(),**kw))+b'\n')
def plan():
    return dict(models=MODELS,cap=256,ignore_eos=True,seed=1,dev_seed=446,grouping='global contiguous, group index %2',
      candidate_depths=KGRID,sweep=GRID,maximum=13,minimum=1,extra='all 2..13 when 13 fails, full 1..15 at 1 and common max',
      replay=32,splits=32,kv='BF16',recurrence='FP32',fix='aligned2',draft='NEXTN top1',
      adaptive='speed8 linearTau11 F1b, FP32 margin .40, individual locks, 3/7/11/15 physical depth buckets',
      paired_reps=3,dev_reps=1,selection='pooled delivered after last first packet / summed decode seconds; ties shorter',
      batches={f'{s}{b}':groups(n,b) for s,n in [('dev',104),('test',256)] for b in range(1,14)},
      test_generation='same head, prompt, seed and end length as D1',dev_generation='same head, seed and end length as D1')
def ordered(i,r,methods):
    a=list(methods)
    if len(a)>2:
        offset=r%len(a);a=a[offset:]+a[:offset]
    if (i+r)%2:a.reverse()
    return a
def sha(f):return sig(Path(f).read_bytes())
def sh(c,path=HOME):subprocess.run(c,cwd=path,check=True)
def old_profile_verified():
    q=HOME/'history'
    assert sha(q/'protocol.json')==PARENT_ID
    prev=read(q/'protocol.json')
    assert canonical(prev['settings'])==canonical(plan()) and prev['engine']==sha(q/'live.sha256')==legacy()['source']
    assert prev['parent']==sha(Path(os.environ['PARENT'])/'run/protocol.json')
    return True
def check_sources():
    p=Path(os.environ['PARENT'])/'run';prev=Path(os.environ['PREVIOUS'])
    state=read(p/'protocol.json');old=read(prev/'manifest.private.json')
    assert state['site']==SITE
    assert state['base']==sha(Path(os.environ['CT_ORIGIN'])/'base.sh')
    from gate import site_devices
    devices=site_devices()
    if SITE=='sh':
        assert state['devices']==old['devices'] and state['base']==old['base_environment']
        assert old_profile_verified()
    else:
        assert SITE=='local' and state['base']=='14a5ced0f3f539732cb161da2c253376b700fe2a2fa175e4d07018ddff093abe'
        assert sha(p/'protocol.json')=='7308d53dbb67e5e80952b2efa7274f9ef43658e4794a87e02cc3a13e2c0d5841'
        assert sha(p/'deploy/4B/engine.sha256')=='b4026c9525c04222d1a0782be9cd28c1e7553ac0c6369230f79016b2a817d721' 
    assert Path(state['python'])==Path(sys.executable)
    assert state['versions']['sglang'].startswith('0.5.19')
    assert state['compact']=='1'
    import shlex
    dirs=subprocess.check_output(['bash','-c','source "$CT_ORIGIN/base.sh"; printf "%s\\n" "$V/models/Qwen3.5-9B" "$M"'],text=True).splitlines()
    assert len(dirs)==2
    for m in [ASSIGNED[SITE]]:
        src=p/'deploy'/m
        sh(['sha256sum','--quiet','-c','engine.sha256'],src)
        base=prev/'deploy/P2'/m
        assert sha(base/'src/online3.py')=='14e6a7badd0090a9ef9c70ef4d2e93048ef540fb24e682f3bd51ad27d68c9ea1'
        t=read(src/'frozen.json')['live']['speed8']['linearTau11']
        if m=='4B':
            assert sig(json.dumps(t,sort_keys=True).encode())=='1c5e6051778d19c0f9d360d15762f4d318323a7f112876e552205d77bb73acb4'
        assert t==read(base/'frozen.json')['live']['speed8']['linearTau11']
        assert t['p12_tau']==.4 and t['feature']=='F1b' and not t['steps'] and t['schedule']==list(range(1,15))
        weights=prev/'repo/results/gdn_ablation384_20261223_1607/data'/(m+'.sha256')
        assert old['models'][m]['weights']==sha(weights)
        sh(['sha256sum','--quiet','-c',str(weights)],Path(dirs[MODELS.index(m)]))
        dst=HOME/'runtime'/m
        dst.mkdir(parents=True,exist_ok=True)
        for f in [*sorted((src/'src').glob('*.py')),src/'frozen.json']:
            receipt(dst/f.relative_to(src),f.read_bytes())
        make_overlay.main(dst/'src',HOME/'overlay')
        inputs=read(HOME/'data'/(m+'.private.json'))
        panel=read(HOME/'data'/(m+'.panel.json'))['panel']
        assert panel['test']==read(HOME/'data/old_ids.json')
        assert [len(inputs[x]) for x in ['test','dev','warm','qual']]==[256,104,16,32]
        seen=set()
        for split,seq in inputs.items():
            hashes=set()
            for i,z in enumerate(seq):
                assert digest(z['input_ids'])==z['input_sha256_uint32le']
                assert {k:v for k,v in z.items() if k!='input_ids'}==panel[split][i]
                hashes.add(digest(z['input_ids']))
            assert hashes.isdisjoint(seen);seen.update(hashes)
    files=[f for d in ['src','overlay','data','runtime'] for f in sorted((HOME/d).rglob('*')) if f.is_file()]
    receipt(OPS/'live.sha256',''.join(sha(f)+'  '+str(f.relative_to(HOME))+'\n' for f in files).encode())
    if SITE=='sh':
        prev=read(HOME/'history/protocol.json')
        assert prev['versions']==state['versions'] and prev['devices']==sig(canonical(devices))
        def names(file):return {s[66:]:s[:64] for s in file.read_text().splitlines()}
        oldfiles=names(HOME/'history/live.sha256'); newfiles=names(OPS/'live.sha256')
        changes={k for k in oldfiles.keys() | newfiles.keys() if oldfiles.get(k)!=newfiles.get(k)}
        allowed={'src/'+s+'.py' for s in ('logic_d','gate','queue_d','archive_d','admit_d','selftest_d')}
        assert changes<=allowed|{'data/parent_seal.json','src/decide_batch.py','data/prev_seal.json'},changes
    parent_file=HOME/'audit_parent/protocol.json'
    parent_meta=read(parent_file)
    assert sha(parent_file)==PRIOR and parent_meta['engine']==sha(HOME/'audit_parent/live.sha256')==inherited()['engine']
    assert parent_meta['site']==SITE and parent_meta['assigned']==ASSIGNED[SITE]
    assert parent_meta['devices']==sig(canonical(devices)) and parent_meta['versions']==state['versions']
    assert parent_meta['parent']==sha(p/'protocol.json') and canonical(parent_meta['settings'])==canonical(plan())
    def filemap(path):return {s[66:]:s[:64] for s in path.read_text().splitlines()}
    f,g=filemap(HOME/'audit_parent/live.sha256'),filemap(OPS/'live.sha256')
    assert {k for k in f.keys()|g.keys() if f.get(k)!=g.get(k)}=={'src/decide_batch.py','src/logic_d.py','src/queue_d.py','src/archive_d.py','data/prev_seal.json'}
    frozen=dict(settings=plan(),site=SITE,assigned=ASSIGNED[SITE],engine=sha(OPS/'live.sha256'),parent=sha(p/'protocol.json'),devices=sig(canonical(devices)),
       origin_commit='1a8b1a713a327bfa47b5356f184cdaacecff4d1e',versions=state['versions'],command='src/entry.sh')
    receipt(OPS/'protocol.json',frozen)
    return sha(OPS/'protocol.json'),devices
def wait_card(i):
    from gate import gpu
    while True:
        assert gpu(i,'uuid')==DEVICES[i] and gpu(i,'name')=='NVIDIA GeForce RTX 4090'
        apps=gpu(i,'pid','compute-apps')
        mib=int(gpu(i,'memory.used'))
        if SITE=='sh' and not apps and mib<256:break
        if SITE=='local':
            from admit_d import eligible
            if eligible(i,DEVICES[i]):break
        event('WAIT_CARD',gpu=i,used=mib);time.sleep(60)
    if shutil.disk_usage(HOME).free<2*2**30:raise RuntimeError('low private disk space')
    for port in [50121+i,50131+i]:
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
            sock.bind(('127.0.0.1',port))
def lane(i,m,task,args,folder):
    wait_card(i)
    folder.mkdir(parents=True,exist_ok=True)
    kwargs={**os.environ,'D_UUID':DEVICES[i],'D_ARGS':canonical(args).decode(),'EARLY_ONLINE_OUT':str(folder)}
    cmd=['bash',str(HOME/'src/entry.sh'),str(i),m,task]
    receipt(folder/'args.json',args)
    with (folder/'private.log').open('ab') as log:
        proc=subprocess.Popen(cmd,env=kwargs,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        receipt(folder/'pid',str(proc.pid).encode(),True)
        rc=proc.wait()
    return rc
def both(func):
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        a=[pool.submit(func,i) for i in [0,1]]
        return [f.result() for f in a]
def slot(i):
    f=OPS/f'slots_{i}.json'
    if not f.exists():
        p=HOME/'private'/f'slots_{i}_{time.time_ns()}'
        assert lane(i,ASSIGNED[SITE],'slots',dict(protocol=PROTOCOL),p)==0,('slot parity',i)
    assert read(f)['verified']
def rawkey(m,b,i,s,a,k,r):return RAW/key(m,b,i,s,a,k,r)
def complete(m,b,i,s,a,k,r):
    folder=rawkey(m,b,i,s,a,k,r);ok=folder/'ok.json'
    if not ok.exists():return False
    done=read(ok);check_block(ok,done['protocol'],PROTOCOL)
    assert len(done['batches'])==len(jobs(s,b,i,r))
    for name,h in done['batches']:assert h==sha(folder/name)
    return True
def classify(log):
    text=log.read_text(errors='replace')[-30000:]
    if 'AR divergence' in text:return 'token_mismatch'
    if 'out of memory' in text.lower() or 'OutOfMemory' in text:return 'OOM'
    if 'Not enough memory' in text or 'KV cache is full' in text or 'KV pool' in text or 'Not enough available memory' in text:return 'capacity'
    if 'no full live schedule' in text:return 'split_schedule'
    if any(x in text for x in ['CUDA error:','illegal memory access']):return 'cuda_error'
    return 'implementation_error'
def failure(m,b,i,a,k):return OPS/'unavailable'/f'{m}-{b}-{i}-{a}{k}.json'
def armrun(m,b,i,a,k,stages):
    stages=[(s,r) for s,r in stages if not complete(m,b,i,s,a,k,r)]
    if not stages:return True
    if failure(m,b,i,a,k).exists():return False
    args=dict(model=m,batch=b,gpu=i,backend=a,k=k,stages=stages,protocol=PROTOCOL)
    name=f'{m}-B{b}-G{i}-{a}{k}-{stages[0][0]}-r{stages[0][1]}-{time.time_ns()}'
    folder=HOME/'private'/name
    event('ENGINE',name=name,**args)
    rc=lane(i,m,'engine',args,folder)
    if rc or not (folder/'done.json').exists():
        kind=classify(folder/'private.log')
        phase=read(folder/'phase.json') if (folder/'phase.json').exists() else {'step':'bootstrap'}
        x=dict(attempt=name,kind=kind,phase=phase['step'],exit=rc,**args)
        event('FAIL',**x)
        if kind in ('capacity','OOM','split_schedule','token_mismatch'):
            receipt(failure(m,b,i,a,k),x);return False
        raise RuntimeError('review failed engine '+name)
    assert all(complete(m,b,i,s,a,k,r) for s,r in stages)
    event('PASSED',name=name,**args)
    return True
def ok(m,b,a,k,split='qual',reps=1):
    return all(complete(m,b,i,split,a,k,r) for i in range(2) for r in range(reps))
def capacity(m,b,keys):
    # Every probe is on held-apart qualification requests; reverse order and real short tail included.
    def test(i):
        if not armrun(m,b,i,'A',0,[('qual',0)]):return
        for a,k in ordered(i,0,keys):armrun(m,b,i,a,k,[('qual',0)])
    both(test)
def d1(m,b):
    capacity(m,b,[('S',3),('R',3)])
    live=[(a,3) for a in ('S','R') if ok(m,b,a,3)]
    if not live:return
    def test(i):
        for r in range(3):
            if not armrun(m,b,i,'A',0,[('test',r)]):return
            for a,k in ordered(i,r,live):armrun(m,b,i,a,k,[('test',r)])
    both(test)
def capable(m,b):
    return all(ok(m,b,a,k) for a in ('S','R') for k in (3,'tau'))
def find_common(m):
    for b in GRID:
        capacity(m,b,[(a,k) for k in [3,'tau'] for a in ('S','R')])
    if not capable(m,13):
        for b in sorted(set(range(2,14))-set(GRID),reverse=True):
            capacity(m,b,[(a,k) for k in [3,'tau'] for a in ('S','R')])
    return max([b for b in range(2,14) if capable(m,b)],default=None)
def scan(m,b,ks):
    # One single-depth engine, not a cohort of 15-wide verified traces. Run held-apart qualification before timing.
    def test(i):
        if not armrun(m,b,i,'A',0,[('qual',0),('dev',0)]):return
        for k in ks:
            for a,h in ordered(i,0,[('S',k),('R',k)]):
                armrun(m,b,i,a,h,[('qual',0),('dev',0)])
    both(test)
def totals(m,b,a,k):
    if not ok(m,b,a,k,'dev'):return
    pieces=[]
    for i in range(2):
        p=rawkey(m,b,i,'dev',a,k,0)
        for file,h in read(p/'ok.json')['batches']:
            r=read(p/file)
            assert canonical(r['summary'])==canonical(check_trace(r))
            assert compare(r,read(rawkey(m,b,i,'dev','A',0,0)/file)) is None
            pieces.append(r['summary'])
    return [sum(z['decode_n'] for z in pieces),sum(z['decode_ns'] for z in pieces)]
def freeze(m,batches,targets):
    scores={}
    for b in sorted(batches):
        scores[str(b)]={}
        for a in ('S','R'):
            stats={};winner=None
            for k in ALL:
                t=totals(m,b,a,k)
                if not t:continue
                stats[str(k)]=t
                if winner is None or t[0]*stats[str(winner)][1]>t[1]*stats[str(winner)][0]:winner=k
            scores[str(b)][a]=dict(best=winner,n_and_ns=stats)
    decision=dict(model=m,protocol=PROTOCOL,targets=targets,scan=scores,plan=sha(OPS/'protocol.json'),
        panel=sha(HOME/'data'/f'{m}.panel.json'),source=sha(OPS/'live.sha256'))
    receipt(OPS/m/'freeze.json',decision)
    event('FROZEN',model=m,targets=targets)
    return scores
def d3(m,b,scores):
    arms=[]
    for a in ('S','R'):
        k=scores[str(b)][a]['best']
        if k:arms.append((a,k))
        if ok(m,b,a,'tau'):arms.append((a,'tau'))
    def test(i):
        for r in range(3):
            if not armrun(m,b,i,'A',0,[('test',r)]):return
            for a,k in ordered(i,r,arms):armrun(m,b,i,a,k,[('test',r)])
    both(test)
def package(m,which):
    from archive_d import collect
    collect(m,which,PROTOCOL)
    event('ARCHIVE_OK',model=m,stage=which)
def run():
    global DEVICES,PROTOCOL
    assert os.environ['D_GO']=='validated' and (OPS/'released.json').exists()
    event('BEGIN')
    PROTOCOL,DEVICES=check_sources()
    both(slot)
    event('SLOTS_OK')
    for m in [ASSIGNED[SITE]]:
        if m=='9B':
            for b in GRID:d1(m,b)
            package(m,'D1')
        end=find_common(m)
        targets=[1]+([end] if end else [])
        if m=='4B':
            for b in targets:d1(m,b)
            package(m,'D1')
        batches=sorted(set(GRID if m=='9B' else [])|set(targets))
        for b in batches:scan(m,b,ALL if b in targets else KGRID)
        data=freeze(m,batches,targets)
        for b in targets:d3(m,b,data)
        package(m,'final')
    receipt(OPS/'complete.json',dict(protocol=PROTOCOL,finished=True))

