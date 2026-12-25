"""Build a fresh private run. Only the matching private r2 tree supplies the engine."""
from plan import *
import sys
CFG=PINS
ENGINE='14e6a7badd0090a9ef9c70ef4d2e93048ef540fb24e682f3bd51ad27d68c9ea1'
def render(scope):
    need(scope in SCOPES,'scope')
    out={'code/tau9_spec.py':(PACK/'tau9_spec.py').read_bytes()}
    for part in ('common',scope):
        for p in sorted((PACK/'runtime'/part).iterdir()):
            if not p.is_file() or p.suffix not in ('.py','.sh'):continue
            k={'verify.sh':'ops/verify.sh','prepare.py':'GDN_TAU40_CrossTask/prepare.py'}.get(p.name,'code/'+p.name)
            need(k not in out,'duplicate code file')
            b=p.read_bytes()
            if p.suffix=='.py':compile(b,str(p),'exec')
            else:subprocess.run(['bash','-n'],input=b,check=True)
            out[k]=b
    need(len(out)==12,'runtime coverage')
    return out
def inputs():
    d=os.environ.get('P2_DIR')
    if d and (Path(d)/'private/messages.jsonl').is_file():
        b=(Path(d)/'private/messages.jsonl').read_bytes()
    else:
        need(os.environ.get('DATA_CACHE'),'locate P2_DIR or set DATA_CACHE')
        env={'__name__':'local_sources'}
        exec(compile((PACK/'runtime/common/prepare.py').read_bytes(),'data_sources','exec'),env)
        bank={r['unit']:r for task in TASKS[:3] for r in env['records'](task,Path(os.environ['DATA_CACHE']),False)}
        buf=[]
        for r in original():
            if r['dataset'] not in TASKS[:3]:continue
            v=bank[r['unit']]
            need(v['prompt_hash']==r['fingerprint'],'prompt mismatch')
            buf.append(json.dumps(dict(unit=v['unit'],user_messages=v['user_messages']),ensure_ascii=False)+'\n')
        b=''.join(buf).encode()
    need(sha(b)==MSGS,'expected original 320-unit P2 short input bank')
    src=[json.loads(x)for x in b.splitlines()]
    chosen={r['unit'] for r in units() if r['dataset'] in TASKS[:3]}
    keep=[x for x in src if x['unit'] in chosen]
    need(len(keep)==len(chosen)==24,'short selection')
    return b''.join((json.dumps(v,ensure_ascii=False)+'\n').encode() for v in keep)
def check_site(prev,origin):
    need((origin/'base.sh').is_file(),'missing base.sh')
    devices=subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],text=True).splitlines()
    meta=rd(prev/'manifest.private.json')
    need(devices==meta['devices'] and len(set(devices))==2,'check 4090 device mapping against r2')
    need(digest(origin/'base.sh')==meta['base_environment'],'base.sh drift')
    for m in MODELS:
        w=prev/'deploy/P2'/m
        need(digest(w/'frozen.json')==CFG[m] and digest(w/'src/online3.py')==ENGINE,'r2 identity')
        for rel,h in meta['files'].items():
            if rel.startswith(f'deploy/P2/{m}/') and ('/src/' in rel or rel.endswith(('execute.sh','input-tokens.json','new-test.json','methods.json','folds.json'))):
                need(digest(prev/rel)==h,'changed private file '+rel)
        for i in '01':need((w/'cache'/i/'triton').is_dir(),'r2 Triton cache missing')
        weight=prev/'repo/results/gdn_ablation384_20261223_1607/data'/(m+'.sha256')
        need(digest(weight)==meta['models'][m]['weights'],'weights list differs')
    return devices
def stage(root):
    prev=Path(os.environ['PREVIOUS']).resolve();origin=Path(os.environ['CT_ORIGIN']).resolve()
    devices=check_site(prev,origin)
    msg=inputs()
    alljobs=csvread(PACK/'jobs.csv')
    put(root/'identity.json',dict(commit=BASE,root=str(root),previous_manifest=digest(prev/'manifest.private.json'),devices=devices,package=digest(PACK/'CHECKSUMS.sha256')))
    for scope in SCOPES:
        d=folder(root,scope)
        for t in ('deploy','checks','ops','private','public'):(d/t).mkdir(parents=True,exist_ok=True)
        for k,b in render(scope).items():put(d/k,b)
        put(d/'ops/origin',(str(origin)+'\n').encode())
        put(d/'private/messages.jsonl',msg if scope=='short' else b'')
        put(d/'history.json',dict(panel='24 exposed P2 short' if scope=='short' else '16 exposed SPEED development subjects',sealed_speed_access=False))
        rows=[x for x in alljobs if x['scope']==scope]
        ids={x['unit'] for x in rows}
        put(d/'jobs.csv',csvbytes(rows));put(d/'selection.csv',csvbytes([r for r in units() if r['unit'] in ids]))
        put(d/'queue.json',dict(base=BASE,scope=scope,physical=len(rows),arms=ARMS,prices=TAUS,anchor=REF,run_id=d.name,jobs=digest(d/'jobs.csv'),selection=digest(d/'selection.csv'),seed=446,inputs=digest(d/'private/messages.jsonl'),package=digest(PACK/'CHECKSUMS.sha256')))
        put(d/'checks/runner.json',{str(p.relative_to(d)):digest(p) for p in sorted((d/'code').iterdir()) if p.is_file()})
