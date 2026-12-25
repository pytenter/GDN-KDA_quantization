from plan import *
import sys,fcntl
CFG=PINS
ENGINE='14e6a7badd0090a9ef9c70ef4d2e93048ef540fb24e682f3bd51ad27d68c9ea1'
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
    subprocess.run(["bash",str(PACK/"runtime/code/site.sh")],check=True)
    return devices

from holdout import getpool,extra,choose,tokenize,validate_bank,HOLD,identity,COUNTS
def stage(root):
    prev=Path(os.environ['PREVIOUS']).resolve();origin=Path(os.environ['CT_ORIGIN']).resolve()
    devices=check_site(prev,origin)
    base=Path(os.environ.get('SPEED_ROOT',prev.parent)).resolve()
    need(base.is_dir(),'missing SPEED_ROOT')
    put(root/'identity.json',dict(commit=BASE,root=str(root),original=str(prev),origin=str(origin),previous_manifest=digest(prev/'manifest.private.json'),devices=devices,package=digest(PACK/'CHECKSUMS.sha256'),base=str(base)))
    for name in ['private','checks','public','ops','deploy']:(root/name).mkdir(exist_ok=True,mode=0o700)
    parts={}
    for p in sorted((PACK/'runtime').rglob('*')):
        if p.suffix not in ('.sh','.py') or not p.is_file():continue
        if p.suffix=='.py':compile(p.read_bytes(),str(p),'exec')
        else:subprocess.run(['bash','-n',str(p)],check=True)
        k=str(p.relative_to(PACK/'runtime'));put(root/k,p.read_bytes());parts[k]=digest(p)
    put(root/'checks/runner.json',parts)
    put(root/'ops/origin',(str(origin)+'\n').encode())
    put(root/'jobs.csv',(PACK/'jobs.csv').read_bytes())
    bank=root/'private/inputs.json'
    registry=base/('.'+SCHEMA+'.json')
    if not (root/'seal.json').exists():
        need(not (root/'protocol.json').exists() and not list((root/'deploy').iterdir()),'unsealed existing deployment')
        if registry.exists():need(rd(registry)['run']==str(root),'reserved panel, use the original RUN with --resume')
        xs=getpool(base);history,proofs=extra(base,prev,root)
        for m in MODELS:
            old=prev/'deploy/P2'/m
            from runtime.GDN_TAU40_CrossTask.prepare import configure
            configure(m,rd(old/'frozen.json'))
            need(set(rd(old/'plans/formal0.json')['formal0']['warm'])==set(BANDS.values()),'old warm inputs')
        chosen,table,counts=choose(xs,history)
        out,src=tokenize(base,chosen)
        put(root/'private/selected.json',chosen)
        put(root/'selection.csv',csvbytes(table))
        put(bank,out)
        put(root/'history.json',dict(identifiers=len(history),history=sha(raw(sorted(history))),sources=proofs,counts=counts,original=COUNTS,archive=HOLD,source=src))
        put(root/'queue.json',dict(base=BASE,physical=1024,models=list(MODELS),arms=list(ARMS),scope='high_entropy/open_books',inputs=64,
            devices=2,per_gpu=512,jobs=digest(root/'jobs.csv'),panel=digest(root/'selection.csv'),history=digest(root/'history.json'),
            fixed=digest(PACK/'data/fixed_dev.csv'),engine=ENGINE,seed=446,rep=1,design=SCHEMA,archive=HOLD))
        put(root/'seal.json',{k:digest(root/k)for k in ['identity.json','jobs.csv','selection.csv','private/inputs.json','private/selected.json','history.json','queue.json','ops/origin','checks/runner.json']})
    for f,h in rd(root/'seal.json').items():need(digest(root/f)==h,f)
    table=csvread(root/'selection.csv');chosen=rd(root/'private/selected.json')
    validate_bank(chosen,rd(bank));validate(csvread(root/'jobs.csv'))
    need([dict(x,length=str(chosen[x['unit']]['n']),fingerprint=chosen[x['unit']]['input_sha256']) for x in panel()]==table,'panel drift')
    # A second process, even under a new run name, cannot silently draw again.
    put(registry,dict(run=str(root),seal=digest(root/'seal.json'),panel=digest(root/'selection.csv')))
    print('SEALED',digest(root/'selection.csv'),rd(root/'history.json')['counts'],flush=True)
