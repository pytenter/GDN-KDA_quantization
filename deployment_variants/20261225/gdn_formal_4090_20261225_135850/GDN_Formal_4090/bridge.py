from plan import *
import sys,fcntl
CFG=PINS
ENGINE='14e6a7badd0090a9ef9c70ef4d2e93048ef540fb24e682f3bd51ad27d68c9ea1'
def check_site(prev,origin):
    need((origin/'base.sh').is_file(),'missing base.sh')
    cards=subprocess.check_output(['nvidia-smi','--query-gpu=name','--format=csv,noheader'],text=True).splitlines()
    need(cards==['NVIDIA GeForce RTX 4090']*2,'two ordinary RTX 4090 required')
    need(os.getenv('GDN_COMPACT','0') in ('0','1'),'GDN_COMPACT must be 0 or 1')
    devices=subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],text=True).splitlines()
    meta=rd(prev/'manifest.private.json')
    need(len(devices)==len(set(devices))==2 and (devices==meta['devices'] or os.getenv('NEW_HOST')=='1'),'check 4090 device mapping against r2')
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

def short_inputs():
 import data_cache
 if os.getenv('P2_DIR'):
  path=Path(os.environ['P2_DIR'])/'private/messages.jsonl'
  items=[json.loads(b) for b in path.read_bytes().splitlines() if b.strip()]
  need(len(items)==len({v['unit'] for v in items})==320,'P2 bank must have 320 subjects')
 else:
  need(os.getenv('DATA_CACHE'),'need P2_DIR or DATA_CACHE')
  items=[v for t in ('MT','GSM','HE')for v in data_cache.records(t,Path(os.environ['DATA_CACHE']),False)]
 lookup={v['unit']:v['user_messages']for v in items}
 out=[]
 for x in panel('short'):
  u=x['unit'];msgs=lookup[u];texts=msgs
  if x['dataset']=='HE':
   pre='Complete the following Python function. Return the complete Python code only, without Markdown or explanation.\n\n'
   need(msgs[0].startswith(pre),'HE template')
   texts=[msgs[0][len(pre):]]
  need(len(msgs)==(2 if x['dataset']=='MT' else 1) and sha(raw(texts))==x['fingerprint'],'P2 prompt drift '+u)
  out.append(dict(unit=u,user_messages=msgs))
 return b''.join((json.dumps(x,ensure_ascii=False)+'\n').encode()for x in out)
def speed_inputs(prev):
 import holdout
 if os.getenv('SPEED_DIR'):
  d=Path(os.environ['SPEED_DIR'])
  need(digest(d/'seal.json')=='a96f5b1dd012b49db4e20f76e33c3f9f05f46a511551914939cfad9413baa257','wrong SPEED archive seal; use the formal run or deterministic rebuild')
  for k in ('selection.csv','private/inputs.json','private/selected.json'):
   need(digest(d/k)==rd(d/'seal.json')[k],'SPEED seal mismatch '+k)
  bank=rd(d/'private/inputs.json');chosen=rd(d/'private/selected.json')
  holdout.validate_bank(chosen,bank)
 else:
  base=Path(os.getenv('SPEED_ROOT',prev.parent)).resolve()
  # All 395+413 entries were eligible in the frozen run. Reconstruct that split
  # against its old digest. Today's exposure set would instead draw new questions.
  chosen,_,counts=holdout.choose(holdout.getpool(base),set())
  need(counts=={'speed8-eligible':395,'speed32-eligible':413},'candidate pool changed')
  bank,_=holdout.tokenize(base,chosen)
 need(len(set(v['input_sha256']for v in bank.values()))==64,'duplicated long input')
 for j in panel('speed'):
  need(len(bank[j['unit']]['input_ids'])==int(j['length']),'SPEED position changed')
 return bank
def stage(root):
 prev=Path(os.environ['PREVIOUS']).resolve();orig=Path(os.environ['CT_ORIGIN']).resolve()
 devices=check_site(prev,orig)
 if devices!=rd(prev/'manifest.private.json')['devices']:print('New 4090 pair, both models will be requalified',flush=True)
 put(root/'identity.json',dict(run_id=root.name,package=digest(PACK/'CHECKSUMS.sha256'),arms=ARMS,devices=devices,python=sys.executable,
  compact=os.getenv('GDN_COMPACT','0')=='1',compiler={k:os.getenv(k)for k in ('CC','CXX','CUDAHOSTCXX')},
  previous=str(prev),source=digest(prev/'manifest.private.json'),origin=str(orig),changed_devices=devices!=rd(prev/'manifest.private.json')['devices']))
 if (root/'prepared.json').is_file():
  for s,h in rd(root/'prepared.json').items():
   d=root/s
   need(digest(d/'seal.json')==h,'phase seal changed')
   for rel,v in rd(d/'seal.json').items():need(digest(d/rel)==v,'changed input '+rel)
  need(set(rd(root/'prepared.json'))==set(SCOPES),'incomplete staging');return
 msg=short_inputs()
 bank=speed_inputs(prev)
 sigs=csvread(PACK/'data/short_token_digests.csv')
 first={x['unit']:x['fingerprint'] for x in sigs}
 need(len(sigs)==640 and len(first)==320 and all(first[x['unit']]==x['fingerprint']for x in sigs),'first-turn pin')
 for s,(limit,n) in SCOPES.items():
  d=root/s
  for folder in ['private','checks','public','ops','deploy']:(d/folder).mkdir(exist_ok=True,parents=True,mode=0o700)
  parts={}
  for p in sorted((PACK/'runtime').rglob('*')):
   if p.suffix not in ('.py','.sh') or not p.is_file():continue
   rel=str(p.relative_to(PACK/'runtime'))
   need('  '+str(p.relative_to(PACK))+'\n' in (PACK/'CHECKSUMS.sha256').read_text(),'unregistered runtime')
   put(d/rel,p.read_bytes());parts[rel]=digest(p)
  put(d/'checks/runner.json',parts)
  put(d/'ops/origin',(str(orig)+'\n').encode())
  put(d/'private/messages.jsonl',msg if s=='short' else b'')
  put(d/'private/first_tokens.json',first if s=='short' else {})
  put(d/'private/inputs.json',bank if s=='speed' else {})
  rows=panel(s)
  if s=='speed':
   for x in rows:x['fingerprint']=bank[x['unit']]['input_sha256']
  put(d/'selection.csv',csvbytes(rows));put(d/'jobs.csv',csvbytes(jobs(s)))
  put(d/'identity.json',rd(root/'identity.json'))
  put(d/'queue.json',dict(base=BASE,scope=s,physical=n,limit=limit,models=MODELS,arms=ARMS,jobs=digest(d/'jobs.csv'),input=digest(d/'private/messages.jsonl'),selection=digest(d/'selection.csv'),dev_fixed=FIXED,policy=PROTOCOL,stats=STATS,devices=devices,seed=446))
  put(d/'seal.json',{f:digest(d/f)for f in (*parts,'checks/runner.json','ops/origin','private/messages.jsonl','private/first_tokens.json','private/inputs.json','selection.csv','identity.json','queue.json','jobs.csv')})
 put(root/'prepared.json',{s:digest(root/s/'seal.json') for s in SCOPES})
 print('SEALED 6912 short + 1152 SPEED, synchronized panel for both devices',flush=True)
