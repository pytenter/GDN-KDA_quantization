"""One independent process per physical card. No CUDA import in the coordinator."""
from design import *
import sys,subprocess,fcntl,argparse,time,socket
from gpu_guard import query
from generate import PARENT
def lane(root,m):return root/'lanes'/m
def identity(m):
    g=DEVICE[m]
    ((idx,name,uid),)=query(g,'gpu=index,name,uuid')
    assert int(idx)==g and name=='NVIDIA GeForce RTX 4090' and uid.startswith('GPU-')
    return uid
def check_lane(root,m,manifest):
    folder=lane(root,m);r=rd(folder/'GENERATION_OK.json')
    p=folder/'protocol.json';meta=rd(p)
    assert meta['parent']==PARENT and meta['uuid']==manifest['uuids'][m]
    assert meta['limit']==OUTPUT_LIMIT and meta['context']==CONTEXT and meta['gpu']==DEVICE[m] and meta['model']==m
    assert r['model']==m and r['gpu']==DEVICE[m] and r['limit']==OUTPUT_LIMIT
    assert r['rows']==5932 and r['checked_spec']==2966 and r['protocol']==sha(p)
    assert r['package']==manifest['package']==meta['package']
    inputs=folder/'private/predictions.jsonl';assert sha(inputs)==r['predictions']
    counts=collections.Counter()
    for line in inputs.open(encoding='utf8'):
        x=json.loads(line)
        assert x['model']==m and x['gpu']==DEVICE[m] and x['limit']==OUTPUT_LIMIT
        counts[x['arm']]+=1
    assert counts=={a:1483 for a in ('A0','A1','Fixed','TAU40')}
    return r
def merge(root,manifest):
    checked={m:check_lane(root,m,manifest) for m in MODELS}
    dest=root/'private/predictions.jsonl'
    save(dest,b''.join((lane(root,m)/'private/predictions.jsonl').read_bytes() for m in MODELS))
    receipt=dict(package=manifest['package'],protocol=sha(root/'dual.json'),mapping=DEVICE,
        counts={m:checked[m]['rows'] for m in MODELS},rows=11864,checked_spec=5932,
        model_protocols={m:checked[m]['protocol'] for m in MODELS},limit=OUTPUT_LIMIT,predictions=sha(dest))
    # Verify all 2,966 four-way pairings before publishing a completion receipt.
    seen={}
    from inputs import dataset
    questions=dataset()
    for line in dest.open(encoding='utf8'):
        r=json.loads(line);unit=(r['model'],r['key'])
        assert questions[r['key']][0]==r['dataset'] and r['text_hash']==h(r['text'].encode())
        group=seen.setdefault(unit,{})
        assert r['arm'] not in group
        group[r['arm']]=(r['input_sha256'],r['output_sha256'],r['output_tokens'],r['stop'],r['text_hash'])
    assert len(seen)==2966
    for group in seen.values():
        assert group['A0'][0]==group['A1'][0] and group['A1']==group['TAU40']==group['Fixed']
    save(root/'GENERATION_OK.json',receipt)
    print('GENERATION_OK 11864; 5932 audited speculative outputs',flush=True)
def score(root):
    py=os.getenv('QUALITY_PYTHON') or sys.executable
    public=root/'Quality_Dual2048_Results'
    done=root/'QUALITY_DONE.json'
    if done.exists():
        a=rd(done)
        assert a['verified'] and a['limit']==OUTPUT_LIMIT and a['mapping']==DEVICE
        assert sha(root/a['archive'])==a['sha256']
        cmd=[py,'-B',str(HERE/'recompute.py'),str(public)]
    else:
        cmd=[py,'-B','-u',str(HERE/'score.py'),str(root)]
    subprocess.run(cmd,env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),check=True)
def start_pair(root,manifest,models,args):
    running={};failures={}
    for m in models:
        try:
            target=lane(root,m)
            if (target/'GENERATION_OK.json').exists() and not args.audit:
                check_lane(root,m,manifest);print('Already verified',m,flush=True);continue
            g=DEVICE[m];base=manifest['base_port']+g*100
            if not args.audit:
                for port in (base+g,base+g+10):
                    with socket.socket() as test:
                        test.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
                        test.bind(('127.0.0.1',port))
            env=dict(os.environ,QUALITY_MODEL=m,QUALITY_UUID=manifest['uuids'][m],QUALITY_ORIGINAL_GPU0=manifest['uuids']['9B'],
                P0_PORT=str(base),RUN=str(target),PYTHONDONTWRITEBYTECODE='1')
            cmd=['bash',str(HERE/'start.sh')]
            if args.probe_only:cmd.append('--probe-only')
            if args.audit:cmd.append('--audit')
            logfile=root/'logs'/(m+'.log')
            with logfile.open('ab') as log:
                running[m]=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,env=env)
            save(root/'logs'/(m+'.pid'),(str(running[m].pid)+'\n').encode(),replace=True)
            print(f'START {m} GPU {g} PID {running[m].pid} log {logfile}',flush=True)
        except Exception as exc:
            failures[m]=str(exc);print('FAILED',m,repr(exc),flush=True)
    while running:
        for m,p in list(running.items()):
            rc=p.poll()
            if rc is None:continue
            running.pop(m)
            if rc:failures[m]=str(rc)
            print('EXIT',m,rc,flush=True)
        if running:time.sleep(2)
    if failures:raise SystemExit('Inspect failed lanes, other work has been retained: '+str(failures))
def main():
    if not __debug__:raise SystemExit('Do not disable assertions')
    os.umask(0o077)
    ap=argparse.ArgumentParser()
    ap.add_argument('--resume',action='store_true')
    ap.add_argument('--only',choices=MODELS)
    ap.add_argument('--no-score',action='store_true')
    x=ap.add_mutually_exclusive_group()
    x.add_argument('--probe-only',action='store_true');x.add_argument('--audit',action='store_true')
    x.add_argument('--score-only',action='store_true');x.add_argument('--merge-only',action='store_true')
    args=ap.parse_args()
    root=Path(os.environ['RUN'])
    assert root.is_absolute() and root.resolve()==root and root.name and not root.is_relative_to(HERE)
    existing=args.resume or args.audit or args.merge_only or args.score_only
    if existing!=root.is_dir():raise SystemExit('Fresh RUN must not exist. Recovery requires an existing RUN and --resume.')
    if args.only and not args.resume and not args.audit:raise SystemExit('Use --only for recovery or audit.')
    if not args.score_only:
        for var in ['P0C','PREVIOUS','CT_ORIGIN']:
            p=Path(os.environ[var]).resolve(strict=True)
            assert not root.is_relative_to(p)
            os.environ[var]=str(p)
    root.mkdir(exist_ok=existing,parents=True)
    with (root/'coordinator.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.score_only:
            assert (root/'GENERATION_OK.json').is_file()
            score(root);return
        for d in ('lanes','private','logs'):(root/d).mkdir(exist_ok=True)
        prior=Path(os.environ['P0C'])
        assert sha(prior/'protocol.json')==PARENT and rd(prior/'DONE.json')['verified']
        if (root/'dual.json').exists():
            manifest=rd(root/'dual.json')
            assert manifest['package']==sha(HERE/'CHECKSUMS.sha256') and manifest['limit']==OUTPUT_LIMIT
            assert manifest['mapping']==DEVICE and len(set(manifest['uuids'].values()))==2
        else:
            assert not list((root/'lanes').iterdir())
            ids={m:identity(m) for m in MODELS}
            assert len(set(ids.values()))==2 and [ids['9B']]==rd(prior/'protocol.json')['devices']
            base=int(os.getenv('QUALITY_BASE_PORT','49721'));assert 1024<base<65380
            manifest=dict(package=sha(HERE/'CHECKSUMS.sha256'),mapping=DEVICE,uuids=ids,base_port=base,limit=OUTPUT_LIMIT,parent=PARENT,context=CONTEXT)
            save(root/'dual.json',manifest)
        if not args.merge_only:
            start_pair(root,manifest,[args.only] if args.only else MODELS,args)
        if args.probe_only:return
        if not all((lane(root,m)/'GENERATION_OK.json').is_file() for m in MODELS):
            if args.only:
                print('This lane has finished. The other lane is pending.');return
            raise SystemExit('Not all lanes have completed, no combined results.')
        merge(root,manifest)
        if not args.no_score and not args.audit:score(root)
if __name__=='__main__':main()
