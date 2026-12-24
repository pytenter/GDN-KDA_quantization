"""Build a new private deployment from the audited r2 without copying its prompts."""
from pathlib import Path
import json,sys,csv,hashlib,os,array,shutil
from transformers import AutoTokenizer
R=Path(__file__).resolve().parents[1]
O=Path(os.environ['PREVIOUS'])
sys.path.insert(0,str(R/'GDN_TAU40_CrossTask'))
from prepare import SD,MODELS
def get(p):return json.loads(p.read_bytes())
def put(p,r):
 p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(r,sort_keys=True,ensure_ascii=False)+'\n')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def hs(ids):return hashlib.sha256(array.array('I',ids)).hexdigest()
def patch(f,old,new):
 t=f.read_text();assert t.count(old)==1,(f,old);f.write_text(t.replace(old,new))
def adapt(w,m):
 f=w/'src/online3.py'
 dim=4096 if m=='9B' else 2560
 assert sha(f)=='14e6a7badd0090a9ef9c70ef4d2e93048ef540fb24e682f3bd51ad27d68c9ea1'
 patch(f,'        spec=None\n',f"""        assert segments.carry.shape==(1,{dim}) and segments.carry.dtype==torch.bfloat16
        spec=Predictor.load(config['paper'],segments,Path(os.environ['ABL_PANEL']))
        write(root/'classifier.json',dict(**config['paper'],carry_dim=segments.carry.shape[-1],start=2,graph=True))
""")
 patch(f,'verify384(segments,rules,config,root)',"verify384(segments,rules,dict(config,methods={g:['linearTau11'] for g in config['methods']}),root)")
 patch(f,'    if os.environ[\'ABL_MODE\']==\'m1formal\':',"    if method!='ar':")
 patch(f,"ref=read(Path(os.environ['ABL_PANEL'])/'ref'/os.environ['DEVICE']/(key+'.json'))","ref=read(out.parent/(os.environ['CROSS_AR'])/'requests'/refname)")
 patch(f,'    assert all(r[\'graph\'] and 1<=r','    assert method=="ar" or all(r[\'graph\'] and 1<=r')
 patch(f,'                method=next(m for m in methods if m in cfg[\'methods\'][g])',"""                method='ar' if args.suite=='ar' else next(m for m in methods if m in cfg['methods'][g])""")
 patch(f,'    tokens=read(root/"input-tokens.json" if args.suite=="diagnose" else Path(os.environ["ABL_PANEL"])/"input-tokens.json")',"""    tokens=read(Path(os.environ['ABL_PANEL'])/'input-tokens.json')
    from turn2 import Turn
    turn=Turn(tokens,out,taskcfg)
    for c in cases:
        if c.get('turn')==2 and args.suite!='ar':turn.prepare(c)""")
 patch(f,'        for c,m,rep in jobs:\n            receipt(e,c,m,rep,tokens,out,cap)',"""        for c,m,rep in jobs:
            if c.get('turn')==2 and m=='ar':turn.prepare(c)
            receipt(e,c,m,rep,tokens,out,cap)""")
 patch(f,'    result.update(job_id=meta',"""    result['history_sha256']=case.get('history_sha256','')
    result.update(job_id=meta""")
 patch(f,"        assert old['protocol_sha']==os.environ['P12_DIGEST']","""        assert old['protocol_sha']==os.environ['P12_DIGEST'] and old['history_sha256']==case.get('history_sha256','')""")
 patch(f,'    if (out/"manifest.json").exists():',"""    manifest['cases']=[dict(key=c['key'],group=c['group'],input_sha256=c['input_sha256'] if c.get('turn')!=2 else 'see-bound-turn2-receipt') for c in cases]
    if (out/"manifest.json").exists():""")
 shutil.copyfile(R/'code/turn2.py',w/'src/turn2.py')
 compile(f.read_text(),str(f),'exec')
def build(m):
 old=O/'deploy/P2'/m
 w=R/'deploy'/m
 assert not w.exists()
 w.mkdir();shutil.copytree(old/'src',w/'src',ignore=shutil.ignore_patterns('__pycache__'))
 shutil.copyfile(old/'execute.sh',w/'execute.sh')
 official=Path(os.environ['O'] if m=='9B' else os.environ['X4'])
 shutil.copyfile(official/'src/paper.py',w/'src/paper.py')
 shutil.copyfile(official/'selected.pt',w/'selected.pt')
 cfg=get(old/'frozen.json')
 assert cfg['cap']==15 and cfg['paper']==dict(alpha=.9,D=3 if m=='9B' else 0,h=.5 if m=='9B' else .9,sha256=sha(w/'selected.pt'))
 assert cfg['paper']['sha256']==('9aeb57881e5f22fdccf95a4d1f4369085db2e22bc31e020bf6f5da2093577b3d' if m=='9B' else '3bae479e142da43e39dda90d288bb8e13984a4e6ba3bcb1c411a8dc9b25f2674')
 assert cfg['bounds']['speed8']['svip-tuned']==.8623298687114018 and cfg['bounds']['speed8']['svip-h16']==1.6
 a=cfg['live']['speed8']['linearTau11'];assert a['feature']=='F1b' and a['p12_tau']==.4 and a['schedule']==list(range(1,15))
 cfg['methods']={g:SD for g in cfg['methods']}
 put(w/'frozen.json',cfg)
 adapt(w,m)
 model=Path(os.environ['V'])/'models/Qwen3.5-9B' if m=='9B' else Path(os.environ['M'])
 tok=AutoTokenizer.from_pretrained(str(model),local_files_only=True)
 assert tok.eos_token_id in (248044,248046)
 jobs=list(csv.DictReader(open(R/'jobs.csv')))
 msgs={x['unit']:x['user_messages'] for x in map(json.loads,(R/'private/messages.jsonl').read_text().splitlines())}
 docs={};tokens={};cases=[];folds={}
 def enc(key,s,turn=1,unit='',fold=-1):
  ids=[]
  if turn==1:
   text=tok.apply_chat_template([dict(role='user',content=s)],add_generation_prompt=True,enable_thinking=False,tokenize=False)
   ids=tok.encode(text,add_special_tokens=False)
   tokens[key]=dict(input_ids=ids,input_sha256=hs(ids))
  if not key.startswith('warm'):
   folds[key]=fold
   cases.append(dict(key=key,turn=turn,unit=unit,group='speed8',role='test',input_sha256=hs(ids) if ids else 'pending'))
 def key(j):return j['unit']+'-t'+str(j['turn'])
 for x in jobs:
  if x['model']==m and x['method']=='ar':enc(key(x),msgs[x['unit']][int(x['turn'])-1],int(x['turn']),x['unit'],x['fold'])
 enc('warm-short','Describe a bicycle in one sentence.')
 enc('qzero','Respond with just the letter Z.')
 enc('qchain','List the integers from 1 to 175, separated by a space. Include all integers.')
 enc('qmix','Describe how the different seasons affect wild birds, in a short paragraph.')
 put(w/'input-tokens.json',tokens);put(w/'folds.json',folds)
 archive=get(old/'new-test.json')['archived_manifest']
 assert archive['model'].split('@')[0]=='Qwen/Qwen3.5-'+m
 put(w/'new-test.json',dict(archived_manifest=archive,prompts=cases))
 for i in [0,1]:
  for qual in [True,False]:
   for stage in ['AR','SD']:
    tag=('qual' if qual else 'run')+stage+str(i)
    methods=['ar'] if stage=='AR' else SD
    if qual:
     rows=[(k,a,dict(job_id='check-'+tag+'-'+k+'-'+a)) for k in ['qzero','qchain','qmix'] for a in methods]
    else:rows=[(key(j),j['method'],j)for j in jobs if j['model']==m and int(j['gpu'])==i and j['stage']==stage]
    meta={k+':'+a+':0':j for k,a,j in rows}
    assert len(meta)==len(rows)
    plan=dict(device=i,band='speed8',mode='test',rep=0,keys=list(dict.fromkeys(k for k,a,j in rows)),jobs=[[k,a,0]for k,a,j in rows],methods=methods,meta=meta,warm=dict(speed8='warm-short'))
    put(w/'plans'/(tag+'.json'),{tag:plan})
 files=[p for p in sorted(w.rglob('*')) if p.is_file()]
 payload=''.join(sha(f)+'  '+str(f.relative_to(R))+'\n'for f in files)
 (w/'checksums').write_text(payload)
 for plan in (w/'plans').glob('*.json'):plan.with_suffix('.sha').write_text(hashlib.sha256((payload+sha(plan)+R.name).encode()).hexdigest())
 print(m,len(cases),len(tokens),sha(w/'frozen.json'),flush=True)
if __name__=='__main__':
 for m in MODELS:build(m)
