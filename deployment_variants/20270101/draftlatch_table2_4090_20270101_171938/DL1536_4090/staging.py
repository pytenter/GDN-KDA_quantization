"""Immutable input/engine staging. No inference and no downloads."""
import os,sys,struct,hashlib,shutil,subprocess,json,importlib.metadata as im,tempfile
from pathlib import Path
from suite import PANEL,HERE,sha,need,load,write,tab,DIGEST,devices
PINS={'9B':'7e36b8b6cdfa27d21170196c86ba734c4af0648349749062892dfae7679d6816',
      '4B':'054a4ec4162978d96052dadd67fe9d8f567bd0cb23ad3068aefe3f34e578a9f1'}
def rd(p):return json.loads(p.read_bytes())
import controller104 as C, patch
import suite as S
DATA=HERE/'data'
def ih(ids):return hashlib.sha256(struct.pack('<%dI'%len(ids),*ids)).hexdigest()
def env(k):return Path(os.environ[k]).expanduser().resolve(strict=True)
def band(u):return 'speed32' if '-speed32-' in u else 'speed8'
def key(j):return j['unit']

def speed_inputs():
    """Only the sealed evaluation split or an explicitly authenticated DL20556 input bank."""
    spec=load(DATA/'speed8.csv')
    if os.environ.get('SPEED_BANK'):
        f=env('SPEED_BANK')
        need(sha(f)==os.environ.get('SPEED_BANK_SHA'),'provide trusted DL20556 bank digest')
        bank=rd(f)
        source=sha(f);sel=None
    else:
        folder=env('SPEED_DIR')
        seal=folder/'seal.json'
        source=sha(seal)
        known='a96f5b1dd012b49db4e20f76e33c3f9f05f46a511551914939cfad9413baa257'
        need(source in (known,os.environ.get('SPEED_SEAL_SHA')),'SPEED seal differs; verify the original archive')
        meta=rd(seal)
        for name in ('selection.csv','private/inputs.json'):
            need(sha(folder/name)==meta[name],'SPEED source drift '+name)
        bank=rd(folder/'private/inputs.json')
        sel={r['unit']:r for r in load(folder/'selection.csv')}
        need(len(bank)==len(sel)==64 and set(bank)==set(sel),'expected sealed 64-question SPEED archive')
    result={}
    for r in spec:
        u=r['unit'];item=bank[u];ids=item['input_ids'];sig=ih(ids)
        need(len(ids)==int(r['length']) and sig==item['input_sha256'],'SPEED length/hash drift '+u)
        if sel is not None:
            need(all(sel[u][name]==r[name] for name in r) and sel[u]['fingerprint']==sig,'bad selection '+u)
        need(0<len(ids)<36639 and all(type(x)==int and 0<=x<248320 for x in ids),'invalid SPEED input')
        result[u]=dict(input_ids=ids,input_sha256=sig)
    need(len(result)==len(set(v['input_sha256'] for v in result.values()))==32,'SPEED duplicate')
    return result,source

def freeze_inputs(root):
    from panel import prepare
    import sort_inputs
    dest=root/'private'
    target=dest/'messages.jsonl'
    speed,digest=speed_inputs()
    write(dest/'speed8.json',speed)
    write(dest/'speed-source.json',dict(source=digest,bank=sha(dest/'speed8.json')))
    if target.exists():
        sort_inputs.verify(target)
        return
    if os.getenv('PREV_BENCH'):
        f=env('PREV_BENCH')/'private/messages.jsonl'
        rows=[json.loads(x) for x in f.read_bytes().split(b'\n') if x.strip()]
    elif os.getenv('BENCH_INPUTS'):
        folder=env('BENCH_INPUTS')
        rows=[]
        for d in ('pilot','holdout'):
            rows.extend(json.loads(x) for x in (folder/(d+'.jsonl')).read_text(encoding='utf-8').split('\n') if x.strip())
    else:
        cache=dest/'sources'
        cache.mkdir(exist_ok=True)
        rows=prepare.select(cache)
    body=sort_inputs.pack([x for x in rows if x['suite'] in S.SIZES])
    write(target,body)
    print('Frozen and verified all 240 RB/AH messages',flush=True)

def build_inputs(root,t,m,tok,old):
    import sort_inputs
    docs=sort_inputs.verify(root/'private/messages.jsonl')
    need(tok.eos_token_id in (248044,248046),'Qwen tokenizer')
    tokens={};cases=[];folds={};used=set()
    # Two distinct frozen RoleBench records have the same rendering after
    # the shipped template trims exactly one leading whitespace character.
    pair=('RB-00-0932','RB-00-2255')
    left,right=[next(x for x in docs if x['id']==i) for i in pair]
    need(all(v['suite']=='RB' and v['split']=='holdout' for v in (left,right)) and left['stratum']==right['stratum'],'unexpected RB cohort')
    need((left['sha256'],right['sha256'])==('6f99990dd260e86e21594f51781ab82447b4736a2ace819c4de87f146c8cdb21','f49c44b18a98e9f751182e5f02ca6efbb38484ebfda05e14f4b1089d88fa4715'),'RB message drift')
    a,b=left['messages'],right['messages']
    need(a[:-1]==b[:-1] and a[-1]['role']==b[-1]['role']=='user' and b[-1]['content'][0].isspace() and b[-1]['content'][1:]==a[-1]['content'],'RB whitespace mismatch')
    def render(msg):
        return tok.apply_chat_template(msg,tokenize=False,enable_thinking=False,add_generation_prompt=True)
    need(render(a)==render(b),'unexpected tokenizer behavior')
    pair_sig=ih(tok.encode(render(a),add_special_tokens=False))
    seen_by_hash={}
    def add(k,msg,warm=False):
        text=tok.apply_chat_template(msg,tokenize=False,enable_thinking=False,add_generation_prompt=True)
        ids=tok.encode(text,add_special_tokens=False)
        need(0<len(ids)<=36638 and all(type(x)==int and 0<=x<248320 for x in ids),'input length or vocabulary '+k)
        sig=ih(ids)
        need(k not in tokens,'duplicate id '+k)
        if sig in used:
            need(sig==pair_sig and len(seen_by_hash[sig])==1 and set(seen_by_hash[sig]+[k])==set(pair),'duplicate tokenized input '+k)
            need(ids==tokens[seen_by_hash[sig][0]]['input_ids'],'expected exact paired input equality')
        seen_by_hash.setdefault(sig,[]).append(k)
        used.add(sig);tokens[k]=dict(input_ids=ids,input_sha256=sig)
        if not warm:
            folds[k]=-1
            cases.append(dict(key=k,unit=k,turn=1,role='test',group=band(k),input_sha256=sig))
    for r in docs:add(r['id'],r['messages'])
    for k,question in zip(S.PROBES,[
        'List the integers from 1 to 175 separated by spaces.',
        'Respond with just the letter Z.',
        'You are a museum guide. Describe the first gallery in a few sentences.',
        'Take notes about these words. '+('orchard island station garden '*750)+'List four distinct words from the notes.']):
        add(k,[dict(role='user',content=question)])
    add('helper',[dict(role='user',content='Explain the following sequence. '+('one three five seven '*1000))],True)
    speed=rd(root/'private/speed8.json')
    for k,r in speed.items():
        need(k not in tokens and r['input_sha256'] not in used,'duplicate SPEED evaluation input')
        tokens[k]=r;folds[k]=-1;used.add(r['input_sha256'])
        cases.append(dict(key=k,unit=k,turn=1,role='test',group=band(k),input_sha256=r['input_sha256']))
    expected={r['unit']:int(r['input_tokens']) for r in load(DATA/'reference.csv') if r['model']==m}
    need(len(expected)==192 and all(len(tokens[k]['input_ids'])==n for k,n in expected.items()),'tokenizer drift from historical evaluation')
    need(len(tokens['helper']['input_ids'])<=36638,'warm context length')
    warm={'speed8':'helper'}
    arc=rd(old/'new-test.json')['archived_manifest']
    need(arc['model'].split('@')[0]=='Qwen/Qwen3.5-'+m,'wrong model')
    capacity=int(arc['argv'][arc['argv'].index('--context-length')+1])
    need(max(len(z['input_ids'])+(4096 if u in speed else 1024) for u,z in tokens.items())+16<=capacity,'context too small')
    need(len(folds)==276 and len(tokens)==277,'panel counts')
    need(len(used)==276 and set(seen_by_hash[pair_sig])==set(pair),'unexpected collision count')
    need(len({tokens[r['id']]['input_sha256'] for r in docs if r['split']=='pilot'})==80 and len({tokens[r['id']]['input_sha256'] for r in docs if r['split']=='holdout'})==159,'split token uniqueness')
    for n,obj in [('input-tokens',tokens),('folds',folds),('warm',warm),('new-test',dict(archived_manifest=arc,prompts=cases))]:
        write(t/(n+'.json'),obj)
    return arc['model']

def stage(root):
    from transformers import AutoTokenizer
    need(sys.version_info>=(3,10) and __debug__ and sys.byteorder=='little','use python>=3.10, assertions, little endian')
    base=env('PREVIOUS');origin=env('CT_ORIGIN')
    meta=rd(base/'manifest.private.json')
    for p in (base,origin,HERE):
        need(not root.is_relative_to(p),'output must be separate '+str(p))
    if not (root/'identity.json').exists():need(shutil.disk_usage(root).free>24*1024**3,'free at least 24 GiB before starting')
    priv=root/'private';priv.mkdir(exist_ok=True)
    for d in ('deploy','logs','cache'):(root/d).mkdir(exist_ok=True)
    freeze_inputs(root)
    py=Path(sys.executable)
    site=dict(panel=PANEL,plan=DIGEST,package=sha(HERE/'SHA256SUMS'),python=str(py),r2=sha(base/'manifest.private.json'),
              base=sha(origin/'base.sh'),env=sha(env('V')/'src/env_gpu.sh'),port=int(os.environ['DL_PORT']),
              devices=devices(),versions={k:im.version(k) for k in ['torch','sglang','triton','numpy','transformers']},models={},
              driver=subprocess.check_output(['nvidia-smi','--query-gpu=index,name,driver_version,power.limit','--format=csv,noheader'],text=True))
    need(site['versions']['sglang'].startswith('0.5.19') and 1024<site['port']<65520,'wrong sglang / ports')
    need(Path(os.environ['SCORE_PY']).samefile(py),'set SCORE_PY to original CT_ORIGIN Python')
    heads=None
    for m in ('9B','4B'):
        old=base/'deploy/P2'/m;w=root/'deploy'/m
        for p in [old/'new-test.json',*sorted((old/'src').rglob('*.py'))]:
            need(sha(p)==meta['files'][str(p.relative_to(base))],str(p))
        need(sha(old/'frozen.json')==PINS[m],'frozen '+m)
        cfg=rd(old/'frozen.json');h=C.main_heads(cfg)
        need(heads is None or heads==h,'transfer head');heads=h
        for g in ('speed8','speed32'):
            q=cfg['live'][g]['linearTau11']
            need(q['feature']=='F1b' and q['p12_tau']==.4 and q['schedule']==list(range(1,15)) and not q['steps'] and not q.get('static') and 'svip-tuned' in cfg['bounds'][g],'expected F1b')
            cfg['methods'][g]=list(S.FIXES)+['dv','specpp','svip-tuned','linearTau11']
        model=(env('V')/'models/Qwen3.5-9B').resolve() if m=='9B' else env('M')
        weights=base/'repo/results/gdn_ablation384_20261223_1607/data'/(m+'.sha256')
        need(sha(weights)==meta['models'][m]['weights'],'weights manifest')
        subprocess.run(['sha256sum','--quiet','-c',str(weights)],cwd=model,check=True)
        paper=env('PAPER'+m[0])
        need(sha(paper/'selected.pt')==cfg['paper']['sha256'] and cfg['cap']==15,'SpecDec++ or kmax')
        need(cfg['paper']==dict(alpha=.9,D=3 if m=='9B' else 0,h=.5 if m=='9B' else .9,sha256=sha(paper/'selected.pt')),'SpecDec++ configuration')
        need(cfg['bounds']['speed8']['svip-tuned']==0.8623298687114018,'SVIP threshold changed')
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
        site['models'][m]=dict(path=str(model),model=ident,engine=sha(w/'engine.sha256'),mtp=meta['models'][m]['mtp'],weights=sha(weights),spec=cfg['paper'],svip_threshold=cfg['bounds']['speed8']['svip-tuned'])
    need(sha(root/'deploy/9B/input-tokens.json')==sha(root/'deploy/4B/input-tokens.json'),'tokenizer mismatch between models')
    site['messages']=sha(priv/'messages.jsonl')
    site['speed']=rd(priv/'speed-source.json')
    write(root/'site.json',site)
    print('Sealed both models, input digests, and both devices',flush=True)
    return site

