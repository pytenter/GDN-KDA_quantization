"""Copy only small metadata, diagnostic token references and hashes. No prompts, activation dumps or raw completions."""
import json,hashlib,sys,difflib,re,collections,subprocess,os,shutil
from pathlib import Path
out=Path(sys.argv[1]);out.mkdir(mode=0o700,parents=True,exist_ok=True)
def rd(x):return json.loads(x.read_bytes())
def sha(x):return hashlib.sha256(x.read_bytes()).hexdigest()
def emit(name,x): (out/name).write_text(json.dumps(x,indent=1,ensure_ascii=False,allow_nan=False))
def copy(p,q):
 if p.is_file():shutil.copyfile(p,out/q)
h=Path(__file__).resolve().parents[2]/'gdn_mtp_component_selection_20261217_2025/main1'
for f in ('runtime.sha256','weights.sha256','rep2.json','rep3.json','unitfix02/result.json','unitfix02/code.sha256','swapped.json'):
 copy(Path(f),f.replace('/','_'))
for p in Path('.').glob('*_disagreement.json'):copy(p,p.name)
meta={};errors=[];diag=[];widths=[];comparisons=[];chains=[];runfiles={}
for d in sorted(Path('.').iterdir()):
 if not (d/'p0.json').exists() or d.name.startswith('cpu_plan'):continue
 if not (d/'driver.rc').exists():continue
 name=d.name
 def status(p):return p.read_text().strip() if p.is_file() else 'incomplete'
 cfg=rd(d/'p0.json')
 rc=status(d/'driver.rc')
 if rc!='0':errors.append(dict(run=name,stage=cfg['stage'],code=rc,reason='AR probe read on scheduler stream before GPU had completed writes; rejected by counter guard' if name in ['orig01','red01'] else 'see private driver log'))
 tabs=[]
 frozen=sha(d/'frozen.sha256')
 runfiles[name]={}
 for p in sorted(d.glob('*.log')):runfiles[name][p.name]=sha(p)
 for p in sorted(d.glob('out/*/manifest.json')):
  q=p.parent;task=q.name
  r=rd(p);argv=r['argv']
  for field in ['--model-path','--speculative-draft-model-path']:
   if field in argv:argv[argv.index(field)+1]='Qwen3.5-9B@'+r['model'].split('@')[-1]
  for field in ['--host','--port','--encoder-bootstrap-port']:
   if field in argv:argv[argv.index(field)+1]='<local>'
  assert r['protocol']==frozen and r['seed']==1 and r['natural_stop']
  r.pop('source_gpu',None)
  r['argv']=argv
  rec=dict(name=task,raw=sha(p),manifest=r,complete=rd(q/'complete.json') if (q/'complete.json').is_file() else None)
  for key in ['physical','graphs','captures','target-path','action-parity']:
   ff=q/(key+'.json')
   if ff.exists():rec[key]=rd(ff)
  captures=[]
  for f in d.glob(task+'.*.log'):
   captures.extend(re.findall(r'P0_(?:CAPTURE|GEMM|SHARD|CLOSED|NORM) [^\n\r]+',f.read_text(errors='replace')))
  rec['calls']=sorted(set(captures))
  tabs.append(rec)
  if cfg['stage'].startswith('diag') and rec['complete']:
   for f in sorted((q/'requests').glob('*.json')):
    z=rd(f);key=z['key'];g=z['group'];dev=cfg['device'];rep=rd(h/'folds.json')[key]['device']^dev
    a=rd(h/'out'/f'{g}-ar-{dev}-{rep}'/'requests'/f'early:{g}:{key}:ar:{rep}.json')
    assert z['input_sha256']==a['input_sha256']
    pos=next((i for i,(x,y)in enumerate(zip(z['ids'],a['ids']),1)if x!=y),None)
    diag.append(dict(run=name,task=task,method=z['method'],key=key,tokens=len(z['ids']),output_sha256=z['output_sha256'],first_a0=pos,end=z['finish'],sha=sha(f)))
 meta[name]=dict(**cfg,rc=rc,protocol=frozen,calls=tabs,source={p.name:sha(p)for p in (d/'src').glob('*.py')})
 for field,arr in [('widths',widths),('comparisons',comparisons),('chain',chains)]:
  p=d/(field+'.json')
  if p.exists():arr.extend(dict(x,run=name) for x in rd(p))
 if (d/'rows.json').exists():
  for f in ('rows.json','independent.json','kln.jsonl','tasks.json','old.json'):copy(d/f,name+'_'+f)
 if name in ('fix02','panel0','short0'):
  delta=[]
  for f in sorted((d/'src').glob('*.py')):
   a=h/'src'/f.name
   if a.exists() and sha(a)==sha(f):continue
   delta.extend(difflib.unified_diff(a.read_text().splitlines(True)if a.exists()else [],f.read_text().splitlines(True),fromfile='a/src/'+f.name if a.exists() else '/dev/null',tofile='b/src/'+f.name))
  (out/(name+'.patch')).write_text(''.join(delta))
for k,v in dict(manifest=meta,failures=errors,diagnostic=diag,widths=widths,comparisons=comparisons,chain=chains,private_log_digests=runfiles).items():emit(k+'.json',v)
emit('original.json',dict(main=sha(h/'frozen.sha256'),ids=sha(h/'input-tokens.json'),prompt_list=sha(h/'new-test.json'),folds=sha(h/'folds.json'),config=sha(h/'config.json'),head=sha(h/'selected.pt'),launcher=sha(h/'run.sh')))
for f in out.glob('*'):
 if f.is_file():
  data=f.read_bytes()
  assert not any(k in data for k in [b'/root/',b'/Users/',b'/data0',b'ssh://',b'root@',b'input_ids":',b'password=']),f
(out/'SHA256SUMS').write_text(''.join(sha(f)+'  '+f.name+'\n'for f in sorted(out.iterdir())if f.is_file()and f.name!='SHA256SUMS'))
print(out,'frozen jobs',len(meta),'diag',len(diag),'width',len(widths),'cross',len(comparisons),'failed',len(errors))
