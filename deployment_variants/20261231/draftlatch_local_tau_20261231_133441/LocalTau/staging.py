"""Immutable input/engine staging. No inference and no downloads."""
import os,sys,struct,hashlib,shutil,subprocess,json,importlib.metadata as im,tempfile
from pathlib import Path
from suite import PANEL,HERE,sha,need,load,write,tab,DIGEST,devices
PINS={'9B':'7e36b8b6cdfa27d21170196c86ba734c4af0648349749062892dfae7679d6816',
      '4B':'054a4ec4162978d96052dadd67fe9d8f567bd0cb23ad3068aefe3f34e578a9f1'}
def rd(p):return json.loads(p.read_bytes())
import controller104 as C, patch, data_cache
DATA=HERE/'data'
def ih(ids):return hashlib.sha256(struct.pack('<%dI'%len(ids),*ids)).hexdigest()
def env(k):return Path(os.environ[k]).expanduser().resolve(strict=True)
def band(u):return 'speed32' if '-speed32-' in u else 'speed8'
def key(j):
    return j['unit']+('-t'+j['turn'] if j['source'].endswith('_short') else '')
def long_bank(m):
    path=os.getenv('DEV_TOKENS')
    if path:
        d=Path(path.replace('{model}',m))
        need(d.is_absolute(),'use an absolute DEV_TOKENS path')
        return rd(d)
    if os.getenv('P1'):
        d=env('P1')/'deploy'/m/'input-tokens.json'
        if d.is_file():return rd(d)
    return {}
def build_inputs(root,t,m,tok,old):
    bank=rd(old/'input-tokens.json');warm=rd(old/'plans/formal0.json')['formal0']['warm']
    tokens={};cases=[];folds={};used=set()
    def add(u,k,ids,expected=None,turn=1):
        need(k not in folds,'duplicate key '+k);folds[k]=-1;sig='pending'
        if turn==1:
            need(0<len(ids)<=36638 and all(type(v)==int and 0<=v<248320 for v in ids),'invalid input '+k)
            sig=ih(ids)
            if expected:need(sig==expected,'input digest '+k)
            tokens[k]=dict(input_ids=ids,input_sha256=sig);used.add(sig)
        cases.append(dict(key=k,unit=u,turn=turn,role='test',group=band(k),input_sha256=sig))
    def encode(txt):
        conv=tok.apply_chat_template([dict(role='user',content=txt)],add_generation_prompt=True,enable_thinking=False,tokenize=False)
        return tok.encode(conv,add_special_tokens=False)
    text={r['unit']:r for d in ('MT','GSM','HE') for r in data_cache.records(d,env('DATA_CACHE'),False)}
    need(len(text)==1563 and tok.eos_token_id in (248044,248046),'question counts/tokenizer')
    lengths={x['unit']:int(x['input_tokens'])for x in load(DATA/'lengths.csv') if x['model']==m and x['turn']=='1'}
    out_msg=[]
    for r in load(DATA/'devs.csv'):
        u=r['unit'];a=text[u]
        need(a['prompt_hash']==r['prompt_hash'] and a['category']==r['category'],'prompt '+u)
        ids=encode(a['user_messages'][0]);need(len(ids)==lengths[u],'dev length '+u)
        add(u,u+'-t1',ids)
        if a['dataset']=='MT':
            out_msg.append(json.dumps(dict(unit=u,user_messages=a['user_messages']),ensure_ascii=False))
            add(u,u+'-t2',[],turn=2)
    write(root/'private/messages.jsonl',('\n'.join(out_msg)+'\n').encode())
    b=long_bank(m)
    longseen=set()
    for r in load(DATA/'dev.csv'):
        u=r['unit'];item=bank.get(u,b.get(u))
        need(item is not None,'missing SPEED dev '+u+'; supply P1 or DEV_TOKENS')
        ids=item['input_ids'];need(len(ids)==int(r['length'])==lengths[u],'SPEED length')
        add(u,u,ids,r['fingerprint']);longseen.add(ih(ids))
    need(len(longseen)==32,'long panels intersect')
    for g,k in list(warm.items()):
        if k in folds or ih(bank[k]['input_ids']) in used:
            k=next(u for u in sorted(bank) if '-'+g+'-' in u and u not in folds and ih(bank[u]['input_ids']) not in used and len(bank[u]['input_ids'])<=36638)
            warm[g]=k
        ids=bank[k]['input_ids']
        tokens[k]=dict(input_ids=ids,input_sha256=ih(ids))
        add('probe-'+g+'-long','probe-'+g+'-long',ids)
    for k,s in [('probe-short','List the integers from 1 to 175 separated by spaces.'),('probe-stop','Respond with just the letter Z.')]:
        add(k,k,encode(s))
    for j in load(HERE/(PANEL+'.csv')):
        if j['model']==m:need(key(j) in folds and (band(key(j))=='speed32')==(j['dataset']=='32K'),'missing key '+key(j))
    arc=rd(old/'new-test.json')['archived_manifest']
    need(arc['model'].split('@')[0]=='Qwen/Qwen3.5-'+m,'wrong model')
    for n,obj in [('input-tokens',tokens),('folds',folds),('warm',warm),('new-test',dict(archived_manifest=arc,prompts=cases))]:
        write(t/(n+'.json'),obj)
    return arc['model']
def stage(root):
    from transformers import AutoTokenizer
    need(sys.version_info>=(3,10) and __debug__ and sys.byteorder=='little','use python>=3.10, assertions, little endian')
    base=env('PREVIOUS');origin=env('CT_ORIGIN')
    meta=rd(base/'manifest.private.json')
    for p in (base,origin,env('DATA_CACHE'),HERE):
        need(not root.is_relative_to(p),'output must be separate '+str(p))
    if not (root/'identity.json').exists():need(shutil.disk_usage(root).free>24*1024**3,'free at least 24 GiB before starting')
    priv=root/'private';priv.mkdir(exist_ok=True)
    for d in ('deploy','logs','cache'):(root/d).mkdir(exist_ok=True)
    py=Path(sys.executable)
    site=dict(panel=PANEL,plan=DIGEST,package=sha(HERE/'SHA256SUMS'),python=str(py),r2=sha(base/'manifest.private.json'),
              base=sha(origin/'base.sh'),env=sha(env('V')/'src/env_gpu.sh'),port=int(os.environ['DL_PORT']),
              devices=devices(),versions={k:im.version(k) for k in ['torch','sglang','triton','numpy','transformers']},models={},
              driver=subprocess.check_output(['nvidia-smi','--query-gpu=index,name,driver_version,power.limit','--format=csv,noheader'],text=True))
    need(site['versions']['sglang'].startswith('0.5.19') and 1024<site['port']<65520,'wrong sglang / ports')
    heads=None
    for m in ('9B','4B'):
        old=base/'deploy/P2'/m;w=root/'deploy'/m
        for p in [old/'input-tokens.json',old/'new-test.json',old/'plans/formal0.json',*sorted((old/'src').rglob('*.py'))]:
            need(sha(p)==meta['files'][str(p.relative_to(base))],str(p))
        need(sha(old/'frozen.json')==PINS[m],'frozen '+m)
        cfg=rd(old/'frozen.json');h=C.main_heads(cfg)
        need(heads is None or heads==h,'transfer head');heads=h
        for g in ('speed8','speed32'):
            q=cfg['live'][g]['linearTau11']
            need(q['feature']=='F1b' and q['p12_tau']==.4 and q['schedule']==list(range(1,15)) and not q['steps'] and not q.get('static') and 'svip-tuned' in cfg['bounds'][g],'expected F1b')
            cfg['methods'][g]=['dv','specpp','svip-tuned','linearTau11']
        model=(env('V')/'models/Qwen3.5-9B').resolve() if m=='9B' else env('M')
        weights=base/'repo/results/gdn_ablation384_20261223_1607/data'/(m+'.sha256')
        need(sha(weights)==meta['models'][m]['weights'],'weights manifest')
        subprocess.run(['sha256sum','--quiet','-c',str(weights)],cwd=model,check=True)
        paper=env('PAPER'+m[0])
        need(sha(paper/'selected.pt')==cfg['paper']['sha256'] and cfg['cap']==15,'SpecDec++ or kmax')
        with tempfile.TemporaryDirectory(dir=root/'deploy') as tmp:
            t=Path(tmp)/'new';t.mkdir()
            shutil.copytree(old/'src',t/'src',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
            shutil.copyfile(paper/'src/paper.py',t/'src/paper.py');shutil.copyfile(paper/'selected.pt',t/'selected.pt')
            patch.adapt(t,m)
            for s in (t/'src').rglob('*.py'):compile(s.read_bytes(),str(s),'exec')
            write(t/'frozen.json',cfg)
            tok=AutoTokenizer.from_pretrained(str(model),local_files_only=True)
            ident=build_inputs(root,t,m,tok,old)
            sums=''.join(sha(f)+'  '+str(f.relative_to(t))+'\n' for f in sorted(t.rglob('*')) if f.is_file())
            write(t/'engine.sha256',sums.encode());(t/'plans').mkdir();(t/'out').mkdir()
            if w.exists():need(sha(t/'engine.sha256')==sha(w/'engine.sha256'),'staged inputs or code changed')
            else:t.rename(w)
        subprocess.run(['sha256sum','--quiet','-c','engine.sha256'],cwd=w,check=True)
        site['models'][m]=dict(path=str(model),model=ident,engine=sha(w/'engine.sha256'),mtp=meta['models'][m]['mtp'],weights=sha(weights),spec=cfg['paper'])
    site['messages']=sha(priv/'messages.jsonl')
    write(root/'site.json',site)
    print('Sealed both models, input digests, and both devices',flush=True)
    return site
