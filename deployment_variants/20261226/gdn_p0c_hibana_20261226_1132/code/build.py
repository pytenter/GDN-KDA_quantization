from design import *
import shutil,sys,subprocess,importlib.metadata
import overlay,panel
def device(i,field):
    return subprocess.check_output(['nvidia-smi','-i',str(i),'--query-gpu='+field,'--format=csv,noheader'],text=True).strip()
def source_run(root,site):
    src=Path(os.environ['PREVIOUS']).resolve()
    assert root.is_absolute() and root==root.resolve() and root.name
    assert all(not root.is_relative_to(k.resolve()) for k in [HERE,src,Path(os.environ['PANEL']),Path(os.environ['CT_ORIGIN'])])
    meta=rd(src/'manifest.private.json')
    devices=[]
    for i in gpus(site):
        assert device(i,'name')=='NVIDIA GeForce RTX 4090'
        uuid=device(i,'uuid')
        assert uuid.startswith('GPU-') and uuid not in devices
        if site=='sh':assert meta['devices'][i]==uuid,'Shanghai UUID/order must match r2'
        devices.append(uuid)
    base=Path(os.environ['CT_ORIGIN'])/'base.sh'
    if site=='sh':assert sha(base)==meta['base_environment']
    assert os.environ['GDN_COMPACT'] in ('0','1')
    assert 1024<int(os.environ['P0_PORT'])<65520
    vals=dict(site=site,run=root.name,revision=REV,package=sha(HERE/'CHECKSUMS.sha256'),
          devices=devices,python=sys.executable,source=sha(src/'manifest.private.json'),
          compact=os.environ['GDN_COMPACT'],base=sha(base),env=sha(Path(os.environ['V'])/'src/env_gpu.sh'),
          versions={x:importlib.metadata.version(x) for x in ('numpy','torch','sglang','triton','transformers')},
          driver=[device(i,'driver_version,power.limit') for i in gpus(site)],
          flags={k:os.getenv(k) for k in ['CC','CXX','CUDAHOSTCXX','NVCC_PREPEND_FLAGS','P0_PORT']},
          models={},bootstrap=B,ref=ORIG,plan=list(scope(site)))
    assert vals['versions']['sglang'].startswith('0.5.19')
    p=panel.read_panel(os.environ['PANEL'],site=='local')
    if site=='local':
        save(root/'private/messages.jsonl',b''.join(raw(dict(unit=u,user_messages=v)) for u,v in sorted(p['short'].items())))
        vals['messages']=sha(root/'private/messages.jsonl')
    for m in MODELS:
        old=src/'deploy/P2'/m
        w=root/'deploy'/m
        weight=src/'repo/results/gdn_ablation384_20261223_1607/data'/(m+'.sha256')
        model=Path(os.environ['V'])/'models/Qwen3.5-9B' if m=='9B' else Path(os.environ['M'])
        assert sha(weight)==meta['models'][m]['weights']
        subprocess.run(['sha256sum','--quiet','-c',str(weight)],cwd=model,check=True)
        assert sha(old/'src/online3.py')==ENGINE and sha(old/'frozen.json')==PINS[m]
        for file in (old/'src').rglob('*.py'):
            assert sha(file)==meta['files'][str(file.relative_to(src))],file
        for x in ('input-tokens.json','new-test.json','plans/formal0.json'):
            assert sha(old/x)==meta['files'][str((old/x).relative_to(src))]
        if not (w/'engine.sha256').exists():
            assert not (w/'out').exists()
            temp=w.with_name('.new-'+m+'-'+str(os.getpid()))
            shutil.copytree(old/'src',temp/'src',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
            overlay.adapt(temp,m)
            for f in (temp/'src').rglob('*.py'):compile(f.read_bytes(),str(f),'exec')
            cfg=rd(old/'frozen.json')
            assert cfg['cap']==15
            for g in ('speed8','speed32'):
                q=cfg['live'][g][TAU]
                assert q['feature']=='F1b' and q['p12_tau']==.4 and q['schedule']==list(range(1,15)) and not q['steps'] and not q.get('static')
                assert 'svip-tuned' in cfg['bounds'][g]
                cfg['methods'][g]=DEPTHS+[TAU]+(['svip-tuned'] if site=='local' else [])
            save(temp/'frozen.json',cfg)
            from transformers import AutoTokenizer
            tok=AutoTokenizer.from_pretrained(str(model),local_files_only=True)
            assert tok.eos_token_id in (248044,248046)
            def encode(s):
                return tok.encode(tok.apply_chat_template([dict(role='user',content=s)],add_generation_prompt=True,
                        enable_thinking=False,tokenize=False),add_special_tokens=False)
            bank=rd(old/'input-tokens.json')
            warm=rd(old/'plans/formal0.json')['formal0']['warm']
            tokens={};cases=[];folds={}
            def add(u,ids,unit=None,t=1,fold=-1,expected=''):
                assert u not in folds
                sig='pending'
                if ids:
                    assert len(ids)+4112<=40750
                    sig=ih(ids)
                    if expected:assert sig==expected,('input drift',u)
                    tokens[u]=dict(input_ids=ids,input_sha256=sig)
                else:assert t==2
                folds[u]=fold
                cases.append(dict(key=u,unit=unit or u,turn=t,role='test',group=band(u),input_sha256=sig))
            for v in rows(HERE/'data/dev.csv'):
                u=v['unit'];ids=bank[u]['input_ids']
                assert len(ids)==int(v['length'])
                add(u,ids,fold=int(v['fold']),expected=v['fingerprint'])
            for u,x in p['speed'].items():add(u,x['input_ids'],expected=x['input_sha256'])
            if site=='local':
                for x in rows(HERE/'data/short_token_digests.csv'):
                    if x['model']!=m:continue
                    u=x['unit'];msgs=p['short'][u]
                    add(u+'-t1',encode(msgs[0]),u,1,expected=x['fingerprint'])
                    if len(msgs)==2:add(u+'-t2',[],u,2)
            assert len(folds)==(480 if site=='local' else 96)
            for k,s in dict(qzero='Respond with just the letter Z.',qchain='List the integers from 1 to 175, separated by a space. Include all integers.',qmix='Describe how the different seasons affect wild birds, in a short paragraph.',q32='Write a short recipe for making tea.').items():add(k,encode(s))
            for g,k in warm.items():
                assert k not in folds
                ids=bank[k]['input_ids']
                assert ih(ids) not in {t['input_sha256'] for t in tokens.values()}
                add('qual-'+g+'-warm',ids)
                tokens[k]=tokens['qual-'+g+'-warm']
            arc=rd(old/'new-test.json')['archived_manifest']
            assert arc['model'].split('@')[0]=='Qwen/Qwen3.5-'+m
            for name,data in [('new-test',dict(archived_manifest=arc,prompts=cases)),('input-tokens',tokens),('folds',folds),('warm',warm)]:save(temp/(name+'.json'),data)
            files=sorted(f for f in temp.rglob('*') if f.is_file())
            save(temp/'engine.sha256',''.join(sha(f)+'  '+str(f.relative_to(temp))+'\n' for f in files).encode())
            temp.rename(w)
        subprocess.run(['sha256sum','--quiet','-c','engine.sha256'],cwd=w,check=True)
        for i in gpus(site):
            cache=w/'cache'/str(i)/'triton'
            orig=old/'cache'/str(i)/'triton'
            if orig.is_dir() and not cache.exists():
                shutil.copytree(orig,cache)
            cache.mkdir(exist_ok=True,parents=True)
        vals['models'][m]=dict(engine=sha(w/'engine.sha256'),source=sha(w/'src/online3.py'),weights=sha(weight),
             mtp=meta['models'][m]['mtp'],model=rd(w/'new-test.json')['archived_manifest']['model'])
    vals['inputs']=h(raw(p))
    save(root/'protocol.json',vals)
    return vals

def bind(root,b,freeze):
    m=b['model'];tag=b['tag'];w=root/'deploy'/m
    cfg=rd(w/'frozen.json')
    if freeze and 'c' in freeze[m]:cfg['p0_hibana_c']=freeze[m]['c']
    jobs=b['jobs']; keys=list(dict.fromkeys(x['key'] for x in jobs))
    meta={x['key']+':'+x['method']+':0':x for x in jobs}
    assert len(meta)==len(jobs)
    t=dict(device=b['gpu'],band='speed8',mode='test',rep=0,keys=keys,jobs=[[x['key'],x['method'],0]for x in jobs],
       methods=list(dict.fromkeys(x['method'] for x in jobs)),meta=meta,warm=rd(w/'warm.json'),config=h(raw(cfg)),
       protocol=sha(root/'protocol.json'))
    for suffix,data in [('.cfg',cfg),('.json',{tag:t}),('.sha',(h(raw({tag:t}))+'\n').encode())]:
        save(w/'plans'/(tag+suffix),data)
