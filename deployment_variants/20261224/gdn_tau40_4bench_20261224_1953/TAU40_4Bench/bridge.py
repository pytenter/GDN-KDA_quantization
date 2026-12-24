"""Generate local-only phase adapters from the hash-pinned repository. Never write to the source tree."""
from plan import *
import sys
CFG={'9B':'7e36b8b6cdfa27d21170196c86ba734c4af0648349749062892dfae7679d6816','4B':'054a4ec4162978d96052dadd67fe9d8f567bd0cb23ad3068aefe3f34e578a9f1'}
ENGINE='14e6a7badd0090a9ef9c70ef4d2e93048ef540fb24e682f3bd51ad27d68c9ea1'
def replace(s,a,b):
    need(s.count(a)==1,'source drift at '+repr(a[:120]));return s.replace(a,b)
def splice(s,a,b,x):
    i=s.index(a);j=s.index(b,i+len(a));return s[:i]+x+s[j:]
def render(files,scope):
    n=COUNTS[scope];long=scope=='speed';mt=0 if long else 32
    cap=4096 if long else 1024
    sd=[ARMS[a] for a in SD]
    src={k[6:]:b.decode() for k,b in files.items() if k.startswith('short/')}
    def patch(name,*args):
        s=src[name]
        for a,b in args:s=replace(s,a,b)
        src[name]=s
    # Only use the original local dataset functions and constants, never the pilot scheduler.
    p=src['prepare.py'].split('def selection(')[0]
    src['prepare.py']=splice(p,'FIXED=','ARMS=',f'SD={sd!r}\n')
    # The frozen r2 already contains all four methods. Reuse all four qualification probes.
    s=src['build.py']
    s=splice(s," patch(f,'        spec=None"," patch(f,'    if os.environ","")
    s=splice(s," official=Path("," adapt(w,m)",''' cfg=get(old/'frozen.json')
 assert sha(old/'frozen.json')==PIN[m]
 assert cfg['cap']==15 and get(old/'methods.json')==METHODS
 curves=get(R/'static.json')['curves']
 for band in ('speed8','speed32'):
  assert cfg['methods'][band]==SD
  for kind in SD:
   q=cfg['live'][band][kind]
   assert q['feature']=='F1b' and q['p12_tau']==.4 and q['schedule']==list(range(1,15)) and not q['steps']
   assert q['heads']==cfg['live'][band]['linearTau11']['heads']
   if kind=='linearStatic11': assert q['static']==curves[band]['survival']
 shutil.copyfile(old/'frozen.json',w/'frozen.json')
''')
    s=replace(s,'def build(m):',f"PIN={CFG!r}\nMETHODS={dict((x,ARMS[x]) for x in SD)!r}\ndef build(m):")
    if long:
        s=splice(s,' def key(j):'," enc('warm-short'",''' def key(j):return j['unit']
 bank=get(old/'input-tokens.json')
 history={r['unit']:r for r in csv.DictReader(open(R/'selection.csv'))}
 warm=get(old/'plans'/'formal0.json')['formal0']['warm']
 assert set(warm)=={'speed8','speed32'} and set(warm.values()).isdisjoint(history)
 for k,v in history.items():
  ids=bank[k]['input_ids']
  assert hs(ids)==v['fingerprint'] and len(ids)==int(v['length']) and len(ids)+4112<=40750
  band='speed32' if v['dataset']=='32K' else 'speed8'
  assert ('-speed32-' in k)==(band=='speed32')
  tokens[k]=dict(input_ids=ids,input_sha256=hs(ids))
  folds[k]=v['fold']
  cases.append(dict(key=k,turn=1,unit=k,group=band,role='test',input_sha256=hs(ids)))
 for k in warm.values():tokens[k]=bank[k]
''')
        s=replace(s," enc('warm-short','Describe a bicycle in one sentence.')"," enc('q32','Write a short recipe for making tea.')\n cases[-1]['group']='speed32'")
        s=replace(s,"['qzero','qchain','qmix']","['qzero','qchain','qmix','q32']")
        s=replace(s,"warm=dict(speed8='warm-short')","warm=warm")
        s=replace(s,"plan=dict(device=i,band='speed8'", "plan=dict(device=i,band='speed32' if i else 'speed8'")
    # Restarting after an interruption must not replace a deployment that has measured data.
    s=replace(s," for m in MODELS:build(m)"," for m in MODELS:\n  w=R/'deploy'/m\n  if w.exists():\n   assert (w/'checksums').is_file() and len(list((w/'plans').glob('*.sha')))==8 and not (w/'out').exists(), 'partial build: preserve run, inspect logs'\n  else: build(m)")
    src['build.py']=s
    # Audit each action, including the cap edge at m=14. Code -1 asks for another observation.
    check='''  assert arm in SD and ms==list(range(1,len(a)+1)) and 1<=len(a)<=14
  assert a==[-1]*(len(ms)-1)+[d] and d in (ms[-1],ms[-1]+1)
  assert type(y['p12_extend'])==bool
  if y['p12_extend']:assert arm=='linearTau11' and d==ms[-1]+1
  if arm.endswith('11'):assert d==ms[-1]+1
  if arm=='linearStatic11':assert d==5 and not y['p12_extend']
  if arm=='linno':assert d==ms[-1] or (d==15 and ms[-1]==14)
'''
    s=src['audit.py']
    s=splice(s,"  if arm!='v3':"," if qual:\n  if pos==1:",check)
    s=splice(s,"  if arm=='linearTau11':"," return y['after']",'''  ck=y['switch_checks']
  assert len(ck)==len(ms)
  for t,v,j in zip(ck,a,ms,strict=True):
   k=t['kstar']; assert j==t['m'] and j<=k<=15
   want=j if k==j and arm in ('linear','linno') else j+1 if j==14 or (k<=j+1 and arm!='linno') else -1
   assert v==want==t['action']
  assert y['p12_extend']==(arm.endswith('11') and ck[-1]['kstar']==ms[-1])
''')
    s=replace(s,"  assert rd(path/'classifier.json')==dict(**pr['models'][m]['spec'],carry_dim=4096 if m=='9B' else 2560,start=2,graph=True)","  assert all(pr['models'][m]['config']==pr['models'][m]['source'] for m in MODELS)")
    s=replace(s,"['comparisons']==2*15*69","['comparisons']==2*len(SD)*15*69")
    s=replace(s,"stat['req']==45","stat['req']=="+str((4 if long else 3)*5))
    s=replace(s,"'partial','classifier','price_check'","'partial','price_check'")
    s=replace(s,"'25e46afb49af9af87717ec143e9a1fe70e2c0f1e'",repr(BASE))
    s=s.replace('72 if qual else 1024',f'72 if qual else {cap}')
    s=replace(s,"def reqname(key,arm):return f'early:speed8:{key}:{arm}:0.json'","def band(key):return 'speed32' if '-speed32-' in key or key=='q32' else 'speed8'\ndef reqname(key,arm):return f'early:{band(key)}:{key}:{arm}:0.json'")
    s=s.replace("['group']=='speed8'", "['group']==band(key)")
    src['audit.py']=s
    patch('adapter.py',("['physical']==2880",f"['physical']=={n}"),("'jobs.csv'))==2880",f"'jobs.csv'))=={n}"),
          ('len(total)==1440',f'len(total)=={n//2}'),
          ("==2880 and counter['A1']==192 and counter['second_turn']==480",f"=={n} and counter['A1']=={n//5} and counter['second_turn']=={mt*20}"),
          ("assert len(bound)==8",f"assert len(bound)=={mt}"))
    if long:
        src['adapter.py']=splice(src['adapter.py'],'def validate_inputs(m,i):','def audit():',"""def validate_inputs(m,i):
 bank=rd(R/'deploy'/m/'input-tokens.json')
 for r in rows(R/'selection.csv'):
  v=bank[r['unit']]
  assert v['input_sha256']==ih(v['input_ids'])==r['fingerprint'] and len(v['input_ids'])==int(r['length'])
 return {}
""")
        patch('progress.py',("key=j['unit']+'-t'+j['turn']","key=j['unit']"))
    patch('progress.py',("remaining=1440-len(complete)","remaining=len(assigned)-len(complete)"))
    patch('engine.sh',('cap=1024',f'cap={cap}'))
    patch('startqual.sh',(' X4=$W',''),('"$PY" -B code/build.py\n"$PY" -B code/freeze.py', '''if [[ ! -f protocol.json ]]; then
 "$PY" -B code/build.py
 "$PY" -B code/freeze.py
else
 "$PY" -B -c 'import sys;sys.path.insert(0,"code");import audit;audit.check_files()'
fi'''))
    patch('freeze.py',("files=['queue.json'","files=['static.json','queue.json'"),("==2880",f'=={n}'),("max_tokens=1024",f"max_tokens={cap}"),
          ("group='speed8'","group="+repr('speed8/speed32' if long else 'speed8')),("controller='P2 FULL40'","controller='ablation4'"),
          ("B=10000,units='dataset/gpu/fold stratified, paired, MT dialogue intact, equal log ratios, CV reselect per draw'","B=50000,units='paired by subject, stratify GPU and MT category or SPEED entropy, equal GPU weight, no fitting'"))
    paths={'prepare.py':'GDN_TAU40_CrossTask/prepare.py','verify.sh':'ops/verify.sh'}
    out={paths.get(k,'code/'+k):s.encode() for k,s in src.items()}
    for k,b in out.items():
        if k.endswith('.py'):compile(b,k,'exec')
        else:subprocess.run(['bash','-n'],input=b,check=True)
    return out
def inputs(files):
    d=os.environ.get('P2_DIR')
    if d and (Path(d)/'private/messages.jsonl').is_file():b=(Path(d)/'private/messages.jsonl').read_bytes()
    else:
        need(os.environ.get('DATA_CACHE'),'set P2_DIR to the prior private short P2 or provide DATA_CACHE')
        env={'__name__':'pilot_data'}
        exec(compile(files['short/prepare.py'],'pinned_prepare','exec'),env)
        bank={r['unit']:r for d in ('MT','GSM','HE') for r in env['records'](d,Path(os.environ['DATA_CACHE']),False)}
        buf=[]
        for r in units(files):
            if r['dataset'] not in TASKS[:3]:continue
            v=bank[r['unit']]
            need(v['prompt_hash']==r['fingerprint'],'prompt mismatch')
            buf.append(json.dumps(dict(unit=v['unit'],user_messages=v['user_messages']),ensure_ascii=False)+'\n')
        b=''.join(buf).encode()
    need(sha(b)==MSGS,'short inputs differ from sealed P2')
    return b
def check_site(files,prev,origin):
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
def stage(root,files):
    prev=Path(os.environ['PREVIOUS']).resolve();origin=Path(os.environ['CT_ORIGIN']).resolve()
    devices=check_site(files,prev,origin)
    msg=inputs(files)
    alljobs=csvread(PACK/'jobs.csv')
    put(root/'identity.json',dict(commit=BASE,root=str(root),previous_manifest=digest(prev/'manifest.private.json'),devices=devices,package=digest(PACK/'CHECKSUMS.sha256')))
    for scope in SCOPES:
        d=folder(root,scope)
        for t in ('deploy','checks','ops','private','public'):(d/t).mkdir(parents=True,exist_ok=True)
        for k,b in render(files,scope).items():put(d/k,b)
        put(d/'ops/origin',(str(origin)+'\n').encode())
        put(d/'private/messages.jsonl',msg if scope=='short' else b'')
        put(d/'static.json',files['static.txt'])
        put(d/'history.json',dict(panel='frozen P2 short' if scope=='short' else '32 exposed SPEED development subjects',sealed_speed_access=False))
        rows=[x for x in alljobs if x['scope']==scope]
        ids={x['unit'] for x in rows}
        put(d/'jobs.csv',csvbytes(rows));put(d/'selection.csv',csvbytes([r for r in units(files) if r['unit'] in ids]))
        put(d/'queue.json',dict(base=BASE,scope=scope,physical=len(rows),arms=ARMS,run_id=d.name,jobs=digest(d/'jobs.csv'),selection=digest(d/'selection.csv'),seed=446,inputs=digest(d/'private/messages.jsonl'),package=digest(PACK/'CHECKSUMS.sha256')))
        put(d/'checks/runner.json',{str(p.relative_to(d)):digest(p) for p in sorted((d/'code').iterdir()) if p.is_file()})
