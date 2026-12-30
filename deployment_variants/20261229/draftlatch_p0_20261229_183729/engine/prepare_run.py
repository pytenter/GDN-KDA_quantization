from design import *
import subprocess,shutil,sys,importlib.metadata as im
import panel,adapt,fit
def speed(base):
    src=Path(os.environ.get('PANEL',base/'gdn_formal_4090_20261225_135850'))
    if src.is_file() or (src/'speed/protocol.json').is_file():
        return panel.read_panel(src)['speed']
    import holdout as ho
    d=Path(os.environ.get('SPEED_DIR',base/'gdn_speed_tau40_holdout_20261225_121308'))
    if (d/'seal.json').exists():
        assert sha(d/'seal.json')=='a96f5b1dd012b49db4e20f76e33c3f9f05f46a511551914939cfad9413baa257'
        for k in ('selection.csv','private/inputs.json','private/selected.json'):
            assert sha(d/k)==rd(d/'seal.json')[k],k
        bank=rd(d/'private/inputs.json')
        ho.validate_bank(rd(d/'private/selected.json'),bank)
        return bank
    root=Path(os.getenv('SPEED_ROOT',base))
    chosen,_,counts=ho.choose(ho.getpool(root),set())
    assert counts=={'speed8-eligible':395,'speed32-eligible':413}
    return ho.tokenize(root,chosen)[0]
def gpu(i,k):
    return subprocess.check_output(['nvidia-smi','-i',str(i),'--query-gpu='+k,'--format=csv,noheader'],text=True).strip()
def bind(root,model,stage,g,ar):
    j=schedule(stage,g,model,ar);w=root/'deploy'/model
    lab=tag(stage,g,ar)
    meta={x['key']+':'+x['method']+':'+str(x['rep']):x for x in j}
    assert len(meta)==len(j)
    t=dict(device=PHYSICAL[model],band='speed8',mode='test',rep=0,keys=list(dict.fromkeys(x['key'] for x in j)),
           methods=list(dict.fromkeys(x['method'] for x in j)),meta=meta,warm=rd(w/'warm.json'),
           jobs=[[x['key'],x['method'],x['rep']] for x in j],protocol=sha(root/'protocol.json'),
           refit=sha(root/'refit.json') if stage in ('main','qual') else None)
    f=w/'plans'/(lab+'.json')
    save(f,{lab:t});save(f.with_suffix('.sha'),(sha(f)+'\n').encode())
    return t
def stage(root):
    base=Path(os.environ['RUNS']);src=Path(os.environ['PREVIOUS']);orig=Path(os.environ['CT_ORIGIN'])
    assert not any(root.is_relative_to(p.resolve()) for p in (src,orig,HERE))
    meta=rd(src/'manifest.private.json')
    assert __debug__ and sys.version_info>=(3,10) and 1024<int(os.environ['DL_PORT'])<65520
    cards=[gpu(i,'uuid') for i in [0,1]]
    assert len(set(cards))==2 and all(gpu(i,'name')=='NVIDIA GeForce RTX 4090' for i in (0,1))
    kind,old=fit.source(base)
    if (root/'protocol.json').exists():
        saved=rd(root/'protocol.json')
        kind,old=saved['dev_source'],saved['dev_path']
        if old:old=Path(old)
    assert kind in ('p1','p01')
    env=dict(routing=PHYSICAL,idle_exception=[int(os.environ[k]) for k in ('DL_IDLE_PID','DL_IDLE_START')],package=sha(HERE/'CHECKSUMS.sha256'),run=root.name,devices=cards,dev_source=kind,dev_path=str(old) if old else '',
             versions={k:im.version(k) for k in ('torch','sglang','triton','numpy','transformers')},python=sys.executable,
             flags={k:os.getenv(k) for k in ['CC','CXX','NVCC_PREPEND_FLAGS','CUDAHOSTCXX','DL_PORT']},
             driver=[gpu(i,'driver_version,power.limit') for i in [0,1]],engine=ENGINE,repo=REV,models={},source=sha(src/'manifest.private.json'),
             env_script=sha(Path(os.environ['V'])/'src/env_gpu.sh'),base=sha(orig/'base.sh'),price=.4,rep_cost=2,
             ring=32,cap=15,tp=1,batch=1,seed=1,compact=True,context=['8K','32K'])
    assert env['versions']['sglang'].startswith('0.5.19')
    if env['base']!=meta['base_environment'] or meta['devices']!=cards:
        assert os.getenv('NEW_HOST')=='1','different host or base.sh, verify migration before NEW_HOST=1'
    if not (root/'protocol.json').exists():assert shutil.disk_usage(root).free>12*1024**3,'free 12 GiB'
    print('Panel and runtime checks',kind,flush=True)
    data=speed(base)
    assert len(data)==64 and len({ih(x['input_ids']) for x in data.values()})==64
    for m in MODELS:
        w=root/'deploy'/m;srcm=src/'deploy/P2'/m
        for p in [srcm/'input-tokens.json',srcm/'new-test.json',srcm/'plans/formal0.json',*list((srcm/'src').rglob('*.py'))]:
            assert sha(p)==meta['files'][str(p.relative_to(src))],p
        assert sha(srcm/'src/online3.py')==ENGINE and sha(srcm/'frozen.json')==PINS[m]
        q=rd(srcm/'frozen.json');head=adapt.validate_cfg(q)
        model=Path(os.environ['V'])/'models/Qwen3.5-9B' if m=='9B' else Path(os.environ['M'])
        weights=src/'repo/results/gdn_ablation384_20261223_1607/data'/(m+'.sha256')
        assert sha(weights)==meta['models'][m]['weights']
        subprocess.run(['sha256sum','--quiet','-c',str(weights)],cwd=model,check=True)
        arc=rd(srcm/'new-test.json')['archived_manifest']
        assert arc['model'].split('@')[0]=='Qwen/Qwen3.5-'+m
        if not (w/'engine.sha256').exists():
            assert not w.exists(),'partial staging, preserve it and use a new RUN'
            temp=w.with_name('.'+m+'.'+str(os.getpid()))
            shutil.copytree(srcm/'src',temp/'src',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
            adapt.adapt(temp)
            assert 'marginal(p,m,self.price)' in (temp/'src/live.py').read_text()
            assert "q['p12_tau']" in (temp/'src/reference.py').read_text()
            for code in (temp/'src').rglob('*.py'):
                compile(code.read_bytes(),str(code),'exec')
            save(temp/'frozen.json',q)
            from transformers import AutoTokenizer
            tok=AutoTokenizer.from_pretrained(str(model),local_files_only=True)
            assert tok.eos_token_id in (248044,248046)
            bank=rd(srcm/'input-tokens.json');warm=rd(srcm/'plans/formal0.json')['formal0']['warm']
            tokens={};cases=[];folds={}
            def add(u,ids,sig=None,fold=-1):
                assert u not in folds and 0<len(ids)<=36638 and all(type(v)==int and 0<=v<248320 for v in ids)
                dig=ih(ids)
                if sig:assert dig==sig
                tokens[u]=dict(input_ids=ids,input_sha256=dig)
                folds[u]=fold
                cases.append(dict(key=u,unit=u,turn=1,role='test',group=band(u),input_sha256=dig))
            extra={}
            if any(v['unit'] not in bank for v in rows(HERE/'data/dev.csv')):
                for d in [os.getenv('DEV_TOKENS'),(old/'deploy'/m/'input-tokens.json') if old else None,
                          base/'gdn_p01_gpu0_20261225_2247/deploy'/m/'input-tokens.json',
                          base/'gdn_tau40_pred_cost_20261225_091236/deploy'/m/'input-tokens.json']:
                    if d and Path(d).is_file():
                        extra.update(rd(d))
            for v in rows(HERE/'data/dev.csv'):
                u=v['unit'];qdev=bank.get(u,extra.get(u))
                assert qdev is not None, 'Missing frozen dev token sequences. Set DEV_TOKENS to archived input-tokens.json.'
                ids=qdev['input_ids'];assert len(ids)==int(v['length'])
                add(u,ids,v['fingerprint'],int(v['fold']))
            for v in rows(HERE/'data/speed.csv'):
                u=v['unit'];z=data[u];assert len(z['input_ids'])==int(v['length'])
                add(u,z['input_ids'],z['input_sha256'])
            assert len({x['input_sha256'] for x in tokens.values()})==96
            txt=tok.apply_chat_template([dict(role='user',content='List the integers from 1 to 175, separated by a space. Include all integers.')],add_generation_prompt=True,enable_thinking=False,tokenize=False)
            add('qchain',tok.encode(txt,add_special_tokens=False))
            for group,key in warm.items():
                ids=bank[key]['input_ids']
                existing={x['input_sha256'] for x in tokens.values()}
                if ih(ids) in existing or key in tokens:
                    k=next((k for k in sorted(bank) if '-'+group+'-' in k and k not in tokens and
                       6500<=len(bank[k]['input_ids'])<=36638 and ih(bank[k]['input_ids']) not in existing),None)
                    assert k is not None,'No disjoint warmup in r2'
                    key=k;warm[group]=k;ids=bank[key]['input_ids']
                add('qual-'+group+'-warm',ids);tokens[key]=tokens['qual-'+group+'-warm']
            for name,obj in [('new-test',dict(archived_manifest=arc,prompts=cases)),('input-tokens',tokens),('folds',folds),('warm',warm)]:save(temp/(name+'.json'),obj)
            files=sorted(f for f in temp.rglob('*') if f.is_file())
            save(temp/'engine.sha256',''.join(sha(f)+'  '+str(f.relative_to(temp))+'\n' for f in files).encode())
            temp.rename(w)
        subprocess.run(['sha256sum','--quiet','-c','engine.sha256'],cwd=w,check=True)
        assert rd(w/'frozen.json')==q
        for i in range(2):
            cache=w/'cache'/str(i)/'triton';origin=srcm/'cache'/str(i)/'triton'
            if not cache.exists() and origin.is_dir() and cards==meta['devices']:shutil.copytree(origin,cache)
            cache.mkdir(parents=True,exist_ok=True)
        env['models'][m]=dict(pack=sha(w/'engine.sha256'),code=sha(w/'src/online3.py'),model=arc['model'],frozen=PINS[m],
           weights=sha(weights),mtp=meta['models'][m]['mtp'],heads=head)
    assert env['models']['9B']['heads']==env['models']['4B']['heads']
    env['speed_hash']=h(raw(data))
    save(root/'jobs.csv',csvb(list(inventory(kind=='collect'))))
    env['jobs']=sha(root/'jobs.csv')
    save(root/'protocol.json',env)
    if kind!='collect':save(root/'refit.sha256',(fit.train(root,kind,old)+'\n').encode())
    return env

