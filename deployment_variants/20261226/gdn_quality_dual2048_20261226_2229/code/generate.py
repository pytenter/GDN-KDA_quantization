"""Generate and validate the quality panel on the prior P0-C host. No data downloads."""
from inputs import *
import audit, argparse, fcntl, shutil, subprocess, time, sys, importlib.metadata
from contextlib import ExitStack
PARENT='7308d53dbb67e5e80952b2efa7274f9ef43658e4794a87e02cc3a13e2c0d5841'
ONLINE='0d8158f09adbb34e2120175b786722f2eec32fcbc26e5931a2ae39cb7634fe2f'
CONTROLS={'9B':'ea7e4c7d48643044778cd22d1b3efb202250fcaf6fdb3314c74c0af60a5d1a09',
          '4B':'b2e8f3d4de6696f17b3c7bb1aa88889adc73c288e1054715357020b8fad4bd2f'}
from gpu_guard import ready
def patch_engine(src):
    assert sha(src)==ONLINE,'Expected the verified P0-C private deploy/<model>/src/online3.py'
    s=src.read_text()
    old="    strict.setup('aligned2',False,ar)"
    new="""    role=os.environ['QUALITY_ROLE']
    assert role in ('A0','A1','Spec') and ar==(role!='Spec')
    if role!='A0':
        strict.setup('aligned2',False,ar)
    proof=Path(os.environ['EARLY_ONLINE_OUT'])/('quality-path-'+str(os.getpid())+'.json')
    proof.write_text(json.dumps(dict(role=role,ar=ar,fix='original' if role=='A0' else 'aligned2',worker=(__name__=='__mp_main__'))))"""
    key="p0=dict(fix='aligned2',stage="
    assert s.count(old)==s.count(key)==1 and 'import os' in s
    s=s.replace(old,new).replace(key,"p0=dict(fix=('original' if os.environ['QUALITY_ROLE']=='A0' else 'aligned2'),stage=")
    # P0-C imports json only inside other helpers on some deployments.
    s=s.replace("    proof=Path(os.environ['EARLY_ONLINE_OUT'])","    import json\n    proof=Path(os.environ['EARLY_ONLINE_OUT'])")
    # Physical card is chosen by UUID. The only visible CUDA device remains logical 0.
    swaps=[
       ("if os.environ['P0_SITE']=='local':assert os.environ['DEVICE']=='0' and not SNAP",
        """assert os.environ['P0_SITE']=='local' and not SNAP
assert os.environ['DEVICE']=={'9B':'0','4B':'1'}[os.environ['QUALITY_MODEL']]
assert os.environ['CUDA_VISIBLE_DEVICES']==os.environ['QUALITY_UUID']==os.environ['P0_UUID']
assert int(os.environ['Q4_LIMIT'])==2048"""),
       ('capacity=int(ref[ref.index("--context-length")+1])',
        'assert int(ref[ref.index("--context-length")+1])>=8192\n    capacity=8192'),
       ('assert len(ids)+4096+16<=40750','assert len(ids)+2048+32<=8192'),
       ('warm["input_ids"],16)','warm["input_ids"][:4096],16)')]
    for a,b in swaps:
        assert s.count(a)==1,a
        s=s.replace(a,b)
    compile(s,str(src),'exec')
    src.write_text(s)
def modeldir(m):
    return Path(os.environ['V'])/'models/Qwen3.5-9B' if m=='9B' else Path(os.environ['M'])
def prepare(root,prior,m):
    from transformers import AutoTokenizer
    parent=rd(prior/'protocol.json')
    assert sha(prior/'protocol.json')==PARENT,'Different P0-C deployment, check lineage'
    assert rd(prior/'DONE.json')['verified'] is True and parent['site']=='local'
    g=DEVICE[m]
    assert parent['devices']==[os.environ['QUALITY_ORIGINAL_GPU0']]
    assert os.environ['P0_UUID']==os.environ['QUALITY_UUID']==os.environ['CUDA_VISIBLE_DEVICES']
    assert int(os.environ['DEVICE'])==g and ((g==0)==(os.environ['P0_UUID']==parent['devices'][0]))
    assert os.environ['P0_SITE']=='local'
    assert parent['base']==sha(Path(os.environ['CT_ORIGIN'])/'base.sh')
    assert parent['env']==sha(Path(os.environ['V'])/'src/env_gpu.sh')
    assert all(importlib.metadata.version(k)==v for k,v in parent['versions'].items())
    assert 1024<int(os.environ['P0_PORT'])<65520
    env=dict(parent=PARENT,package=sha(HERE/'CHECKSUMS.sha256'),run=root.name,model=m,gpu=g,uuid=os.environ['P0_UUID'],context=CONTEXT,
             versions=parent['versions'],models={},limit=OUTPUT_LIMIT,port=int(os.environ['P0_PORT']),
             config=dict(seed=1,batch=1,natural_eos=True,thinking=False,fixed=FIXED,q=0.4,ring=32),data=[GSM,HE])
    old=prior/'deploy'/m;w=root/'deploy'/m
    base=parent['models'][m]
    assert sha(old/'engine.sha256')==base['engine'] and base['source']==ONLINE
    subprocess.run(['sha256sum','--quiet','-c','engine.sha256'],cwd=old,check=True)
    weights=Path(os.environ['PREVIOUS'])/'repo/results/gdn_ablation384_20261223_1607/data'/(m+'.sha256')
    assert sha(weights)==base['weights']
    subprocess.run(['sha256sum','--quiet','-c',str(weights)],cwd=modeldir(m),check=True)
    config=old/'plans'/('short'+m+'0R0.cfg')
    original=old/'out'/('short'+m+'0R0')/'controller.json'
    assert sha(original)==CONTROLS[m] and rd(config)==rd(original)
    cfg=rd(config);q=cfg['live']['speed8'][TAU]
    assert cfg['cap']==15 and q['feature']=='F1b' and q['p12_tau']==.4 and not q.get('static')
    assert q['schedule']==list(range(1,15)) and not q['steps']
    if not w.exists():
        tmp=w.with_name('.'+m+'.'+str(os.getpid()));tmp.mkdir(parents=True)
        shutil.copytree(old/'src',tmp/'src',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
        patch_engine(tmp/'src/online3.py')
        shutil.copyfile(config,tmp/'frozen.json')
        warm=rd(old/'warm.json')
        tok=AutoTokenizer.from_pretrained(str(modeldir(m)),local_files_only=True)
        previous=rd(old/'input-tokens.json')
        ids,cases=bank(tok,m,previous)
        for k in warm.values():
            assert k not in ids and ih(previous[k]['input_ids'])==previous[k]['input_sha256']
            ids[k]=previous[k]
        arc=rd(old/'new-test.json')['archived_manifest']
        assert arc['model']==base['model']
        save(tmp/'warm.json',warm);save(tmp/'input-tokens.json',ids)
        save(tmp/'folds.json',{c['key']:-1 for c in cases})
        save(tmp/'new-test.json',dict(archived_manifest=arc,prompts=cases))
        files=sorted(f for f in tmp.rglob('*') if f.is_file())
        save(tmp/'engine.sha256',''.join(sha(f)+'  '+str(f.relative_to(tmp))+'\n' for f in files).encode())
        tmp.rename(w)
    subprocess.run(['sha256sum','--quiet','-c','engine.sha256'],cwd=w,check=True)
    assert sha(w/'frozen.json')==sha(config)
    env['models'][m]=dict(base,source=sha(w/'src/online3.py'),engine=sha(w/'engine.sha256'))
    # Compare against this model's actual validated reference, even though its previous physical card was 0.
    reference=rd(old/'out'/('short'+m+'0R0')/'mtp_check.json')
    assert reference==base['mtp'][0]
    env['models'][m]['mtp_reference']=reference
    (w/'cache'/str(g)/'triton').mkdir(parents=True,exist_ok=True)
    save(root/'protocol.json',env)
    return env
def run_one(root,b,env,verify):
    m,tag,role=b['model'],b['tag'],b['arm']
    bind(root,b)
    out=root/'deploy'/m/'out'/tag;log=root/'logs'/(tag+'.log')
    print('CHECK',tag,len(b['jobs']),flush=True)
    if not (out/'complete.json').exists():
        assert not verify,'missing '+tag
        for retry in range(3):
            assert not list(out.glob('*.divergence.json')),'Preserve the mismatch for investigation'
            if out.exists():audit.check(root,b,env,None,partial=True)
            ready(root,m)
            if shutil.disk_usage(root).free<2*1024**3:raise RuntimeError('Insufficient disk space')
            print('START',tag,'attempt',retry+1,time.strftime('%F %T'),flush=True)
            with log.open('ab') as f:
                rc=subprocess.run(['bash',str(HERE/'worker.sh'),str(DEVICE[m]),m,tag,b['ar'],b['backend'],'short',str(OUTPUT_LIMIT)],
                   stdout=f,stderr=subprocess.STDOUT,env=dict(os.environ,QUALITY_ROLE=role),pass_fds=(int(os.environ['QUALITY_GPU_LOCK']),)).returncode
            if rc==0:break
            tail=log.read_bytes()[-4096:]
            if retry==2 or not any(y in tail for y in (b'Connection reset by peer',b'BrokenPipeError',b'Timed out')):
                raise RuntimeError('GPU worker failed. Inspect '+str(log))
            time.sleep(45)
    proofs=[rd(x) for x in out.glob('quality-path-*.json')]
    assert proofs and all(p['role']==role and p['ar']==(role!='Spec') and p['fix']==('original' if role=='A0' else 'aligned2') for p in proofs)
    data,proof=audit.check(root,b,env,None)
    save(root/'checks'/(tag+'.json'),dict(rows=h(csvb(data)),proof=proof))
    print('PASS',tag,len(data),flush=True)
    return data
def export(root,measured,m):
    from transformers import AutoTokenizer
    records=[]
    tok=AutoTokenizer.from_pretrained(str(modeldir(m)),local_files_only=True)
    for v in measured:
        assert v['model']==m and v['gpu']==DEVICE[m] and v['limit']==OUTPUT_LIMIT
        u=v['key'];tag=v['tag'];method=v['method']
        role='A0' if tag.endswith('A0') else 'A1' if tag.endswith('A1') else 'TAU40' if method==TAU else 'Fixed'
        f=root/'deploy'/m/'out'/tag/'requests'/audit.name(u,method)
        assert sha(f)==v['raw_sha']
        z=rd(f);ids=z['ids']
        txt=tok.decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=False)
        r={k:v[k] for k in ('model','gpu','limit','key','dataset','input_sha256','output_sha256','output_tokens','stop','seconds','decode_seconds','decode_tokens','method','raw_sha')}
        records.append(dict(**r,arm=role,text=txt,text_hash=h(txt.encode())))
    assert len(records)==5932
    p=root/'private/predictions.jsonl'
    save(p,b''.join(map(raw,records)))
    save(root/'GENERATION_OK.json',dict(protocol=sha(root/'protocol.json'),package=sha(HERE/'CHECKSUMS.sha256'),
         model=m,gpu=DEVICE[m],limit=OUTPUT_LIMIT,rows=len(records),predictions=sha(p),checked_spec=2966))
    print('GENERATION_OK',m,'5932 formal requests',flush=True)
def main():
    if not __debug__:raise SystemExit('Python assertions required')
    os.umask(0o077)
    p=argparse.ArgumentParser()
    p.add_argument('--probe-only',action='store_true')
    p.add_argument('--audit',action='store_true')
    args=p.parse_args()
    prior=Path(os.environ['P0C']).resolve(strict=True)
    root=Path(os.environ['RUN'])
    m=os.environ['QUALITY_MODEL'];g=DEVICE[m]
    assert root.is_absolute() and root.resolve()==root and root.name==m
    assert root.parent.name=='lanes'
    assert all(not root.is_relative_to(v.resolve()) for v in (HERE,prior,Path(os.environ['PREVIOUS'])))
    root.mkdir(exist_ok=True,parents=True)
    with ExitStack() as st:
        locks=[root/'master.lock']
        if not args.audit:locks.append(Path('/tmp')/f'gdn-replay-long-gpu{g}.lock')
        for path in locks:
            lock=st.enter_context(path.open('a'));fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for k in ('deploy','checks','logs','private'):(root/k).mkdir(exist_ok=True)
        if not args.audit:
            os.environ['QUALITY_GPU_LOCK']=str(lock.fileno())
            ready(root,m)
        env=prepare(root,prior,m)
        for b in blocks(m,True):run_one(root,b,env,args.audit)
        print('PROBES_OK',m,flush=True)
        if args.probe_only:return
        measured=[]
        for b in blocks(m):measured.extend(run_one(root,b,env,args.audit))
        export(root,measured,m)
if __name__=='__main__':main()
