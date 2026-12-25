"""Build a new private deployment from the audited r2 without copying its prompts."""
from pathlib import Path
import json,sys,csv,hashlib,os,array,shutil
from transformers import AutoTokenizer
R=Path(__file__).resolve().parents[1]
O=Path(os.environ['PREVIOUS'])
sys.path.insert(0,str(R/'GDN_TAU40_CrossTask'))
from prepare import MODELS,configure,engine_sd,sd_for,band,PINS
def get(p):return json.loads(p.read_bytes())
def put(p,r):
 p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.part');tmp.write_text(json.dumps(r,sort_keys=True,ensure_ascii=False)+'\n');tmp.replace(p)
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
 patch(f,"if method.startswith('svip-h') and method not in cfg['methods'][g]","if method!='ar' and method not in cfg['methods'][g]")
 assert "marginal(p,m,self.price)" in (w/'src/live.py').read_text()
 assert "q['p12_tau']" in (w/'src/reference.py').read_text()
 compile(f.read_text(),str(f),'exec')
def build(m):
 old=O/'deploy/P2'/m
 final=R/'deploy'/m
 w=R/'deploy'/('.staging-'+m+'-'+str(os.getpid()))
 assert not final.exists() and not w.exists()
 w.mkdir();shutil.copytree(old/'src',w/'src',ignore=shutil.ignore_patterns('__pycache__'))
 shutil.copyfile(old/'execute.sh',w/'execute.sh')
 official=Path(os.environ.get('PAPER'+m[0]) or (os.environ['O'] if m=='9B' else os.environ['X4']))
 shutil.copyfile(official/'src/paper.py',w/'src/paper.py')
 shutil.copyfile(official/'selected.pt',w/'selected.pt')
 assert sha(old/'frozen.json')==PINS[m]
 cfg=get(old/'frozen.json')
 assert cfg['cap']==15 and cfg['paper']==dict(alpha=.9,D=3 if m=='9B' else 0,h=.5 if m=='9B' else .9,sha256=sha(w/'selected.pt'))
 assert cfg['paper']['sha256']==('9aeb57881e5f22fdccf95a4d1f4369085db2e22bc31e020bf6f5da2093577b3d' if m=='9B' else '3bae479e142da43e39dda90d288bb8e13984a4e6ba3bcb1c411a8dc9b25f2674')
 cfg=configure(m,cfg)
 put(w/'frozen.json',cfg)
 adapt(w,m)
 model=Path(os.environ['V'])/'models/Qwen3.5-9B' if m=='9B' else Path(os.environ['M'])
 tok=AutoTokenizer.from_pretrained(str(model),local_files_only=True)
 assert tok.eos_token_id in (248044,248046)
 jobs=list(csv.DictReader(open(R/'jobs.csv')))
 bank=get(old/'input-tokens.json')
 history={r['unit']:r for r in csv.DictReader(open(R/'selection.csv'))}
 warm=get(old/'plans/formal0.json')['formal0']['warm']
 assert len(history)==64 and set(warm)=={'speed8','speed32'} and set(warm.values()).isdisjoint(history)
 tokens=get(R/'private/inputs.json');assert set(tokens)==set(history)
 cases=[];folds={}
 def add(k,ids,g):
  assert len(ids)+4112<=40750 and band(k)==g and k not in folds
  tokens[k]=dict(input_ids=ids,input_sha256=hs(ids))
  folds[k]=-1
  cases.append(dict(key=k,turn=1,unit=k,group=g,role='test',input_sha256=hs(ids)))
 for k,v in history.items():
  ids=tokens[k]['input_ids']
  assert len(ids)==int(v['length']) and hs(ids)==v['fingerprint']==tokens[k]['input_sha256']
  add(k,ids,'speed32' if v['dataset']=='32K' else 'speed8')
 used={v['fingerprint'] for v in history.values()}
 for g,k in warm.items():
  assert hs(bank[k]['input_ids']) not in used
  tokens[k]=bank[k]
 quals=[]
 for k,msg in [('qzero','Respond with just the letter Z.'),('qchain','List the integers from 1 to 175, separated by a space. Include all integers.'),('qmix','Describe how the different seasons affect wild birds, in a short paragraph.'),('q32','Write a short recipe for making tea.')]:
  text=tok.apply_chat_template([dict(role='user',content=msg)],add_generation_prompt=True,enable_thinking=False,tokenize=False)
  add(k,tok.encode(text,add_special_tokens=False),band(k));quals.append(k)
 for g in ('speed8','speed32'):
  k='qual-'+g+'-dev'
  choices=sorted(z for z in bank if '-'+g+'-' in z and z not in warm.values() and 6500<=len(bank[z]['input_ids'])<=36638)
  ids=bank[choices[0] if choices else warm[g]]['input_ids']
  assert hs(ids) not in used
  add(k,ids,g);quals.append(k)
 put(w/'input-tokens.json',tokens);put(w/'folds.json',folds)
 archive=get(old/'new-test.json')['archived_manifest']
 assert archive['model'].split('@')[0]=='Qwen/Qwen3.5-'+m
 put(w/'new-test.json',dict(archived_manifest=archive,prompts=cases))
 for i in [0,1]:
  for qual in [True,False]:
   for stage in ['AR','SD']:
    tag=('qual' if qual else 'run')+stage+str(i)
    methods=['ar'] if stage=='AR' else engine_sd(m)
    if qual:
     rows=[(k,a,dict(job_id='check-'+tag+'-'+k+'-'+a)) for k in quals for a in (['ar'] if stage=='AR' else sd_for(m,band(k)))]
    else:rows=[(j['unit'],j['method'],j)for j in jobs if j['model']==m and int(j['gpu'])==i and j['stage']==stage]
    meta={k+':'+a+':0':j for k,a,j in rows}
    assert len(meta)==len(rows)
    plan=dict(device=i,band='speed32' if i else 'speed8',mode='test',rep=0,keys=list(dict.fromkeys(k for k,a,j in rows)),jobs=[[k,a,0]for k,a,j in rows],methods=methods,meta=meta,warm=warm)
    put(w/'plans'/(tag+'.json'),{tag:plan})
 files=[p for p in sorted(w.rglob('*')) if p.is_file()]
 payload=''.join(sha(f)+'  '+str((final/f.relative_to(w)).relative_to(R))+'\n'for f in files)
 (w/'checksums').write_text(payload)
 for plan in (w/'plans').glob('*.json'):plan.with_suffix('.sha').write_text(hashlib.sha256((payload+sha(plan)+R.name).encode()).hexdigest())
 w.rename(final);w=final
 print(m,len(cases),len(tokens),sha(w/'frozen.json'),flush=True)
if __name__=='__main__':
 for m in MODELS:
  w=R/'deploy'/m
  if w.exists():
   assert (w/'checksums').is_file() and len(list((w/'plans').glob('*.sha')))==8 and not (w/'out').exists(), 'partial build: preserve run, inspect logs'
  else:build(m)
