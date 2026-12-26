"""Only anonymized timing fields leave private GPU run directories."""
from plan import *
from runtime.GDN_TAU40_CrossTask.prepare import band
import sys,zipfile,shutil
import recompute as calc
PREFIX='GDN_Formal_4090_Results'
COLUMNS=('job_id model dataset gpu unit stratum turn stage position max_new_tokens method fresh ids_equal input_tokens output_tokens decode_tokens stop ttft seconds decode_seconds '
         'rounds verify_count non_emitting proposed accepted decisions feedback_reads one_more wall_ns sync_ns switch_ns depth_hist').split()
def check_records(d):
 a=rd(d/'audit_raw.json');pr=rd(d/'protocol.json');q=rd(d/'queue.json')
 n=q['physical'];need(q['scope']==d.name and (q['limit'],n)==SCOPES[d.name] and tuple(q['arms'])==ARMS,'phase')
 need(rd(d/'identity.json')==rd(d.parent/'identity.json') and q['devices']==rd(d/'identity.json')['devices'],'device binding')
 need(a['run_id']==d.name and a['protocol']==digest(d/'protocol.json') and a['physical']==n,'audit identity')
 need(all(a[k] is True for k in ('a1_ok','identity_ok','timing_ok','policy_ok','coverage_ok','graph_ok')),'raw audit')
 need(pr['run_id']==d.name and pr['base']==BASE and pr['inputs']==q,'protocol')
 need(pr['sampler']==dict(max_tokens=q["limit"],seed=1,temperature=0,top_k=1,thinking=False,eos='natural'),'sampler')
 for f,h in pr['files'].items():need(digest(d/f)==h,f)
 for m in MODELS:
  subprocess.run(['sha256sum','-c','--quiet',f'deploy/{m}/checksums'],cwd=d,check=True)
 need(not list((d/'deploy').glob('*/out/*/*.divergence.json')),'unresolved divergence')
 need(len(rd(d/'checks/qualification.json'))==4,'qualification')
 data=[]
 for i in '01':
  f=f'gpu{i}.csv'
  need(a['sha256'][f]==digest(d/f),'changed ledger')
  part=csvread(d/f);need(len(part)==n//2,'card coverage');data.extend(part)
 panel={x['unit']:x for x in csvread(d/'selection.csv')}
 need(len(panel)==(320 if d.name=="short" else 64),'scope size')
 need(len(set(x['raw_sha']for x in data))==n,'duplicated receipt')
 refs={}
 for x,j in zip(data,jobs(d.name),strict=True):
  need(all(x[k]==v for k,v in j.items()) and x['run_id']==d.name and x['protocol']==a['protocol'],'wrong job')
  u=x['unit'];m=x['model'];g=x['gpu']
  if panel[u]["length"]:need(x['input_sha256']==panel[u]['fingerprint'] and x['input_tokens']==panel[u]['length'],'input drift')
  ref=refs.setdefault((m,u,x['turn']),x)
  need(ref['method']=='ar' and all(ref[k]==x[k] for k in ('output_sha256','stop','output_tokens','input_sha256','history_sha256')),'AR readback')
  need(x['history_sha256']==(refs[m,u,'1']['output_sha256'] if x['turn']=='2' else ''),'MT history')
  f=d/'deploy'/m/'out'/('run'+x['stage']+g)
  key=key_for(j)
  fn='early:'+band(key)+':'+key+':'+x['method']+':0.json'
  need(digest(f/'requests'/fn)==x['raw_sha'],'stale receipt')
  if x['stage']=='SD':need(digest(f/'rounds'/fn)==x['rounds_sha256'],'round hash')
 c=a['counts']
 need(len(refs)==c['A1']==n//len(q['arms']) and c['requests']==n and c['output_tokens']==sum(int(x['output_tokens']) for x in data),'audit totals')
 return [{k:x[k]for k in COLUMNS}for x in data]
def finish(root):
 arms=rd(root/'identity.json')['arms']
 data=[];plan=[];protocols={};out=root/'tables'
 out.mkdir(exist_ok=True)
 names=[]
 def add(fn,b):
  put(out/fn,b);names.append(fn)
 private=[]
 for s in SCOPES:
  d=root/s
  private.append(rd(d/'protocol.json'))
  need(rd(d/'COMPLETED.json')['audit']==digest(d/'audit_raw.json'),'scope audit')
  data.extend(check_records(d));plan.extend(jobs(s));protocols[s]=digest(d/'protocol.json')
  for file in ('feedback.csv.gz','rounds.csv.gz','packets.csv.gz'):
   fn=s+'_'+file;src=d/'public'/file
   if not (out/fn).exists():shutil.copyfile(src,out/(fn+'.part'));(out/(fn+'.part')).replace(out/fn)
   need(calc.sha(out/fn)==calc.sha(src),'public traces')
   names.append(fn)
 for key in ('runtime','models','devices','python','base_script'):
  need(private[0][key]==private[1][key],'environment drift '+key)
 for m in MODELS:
  for f in ['src/online3.py','src/v3_segments.py','src/window_policy.py','src/paper.py','selected.pt','frozen.json']:
   need(len({digest(root/s/'deploy'/m/f) for s in SCOPES})==1,'cross-phase source drift')
 calc.validate(data,plan,arms)
 add('jobs.csv',csvbytes(plan));add('requests.csv',csvbytes(data))
 add('recompute.py',(PACK/'recompute.py').read_bytes())
 for fn in ('tracecheck.py','window_policy.py'):add(fn,(PACK/'runtime/code'/fn).read_bytes())
 add('design.json',raw(dict(protocols=protocols,revision=BASE,source_package=digest(PACK/'CHECKSUMS.sha256'),arms=arms,dev_fixed=FIXED,stats=STATS,policy=PROTOCOL,models=MODELS,
  jobs_sha256=digest(out/'jobs.csv'),main=7168,supplementary=896,greedy=True,seed=1,batch=1,caps={'short':1024,'speed':4096},
  counts={s:rd(root/s/'audit_raw.json')['counts'] for s in SCOPES},gpu='2 x RTX 4090 TP1',runtime=private[0]['runtime'],compact=rd(root/'identity.json')['compact'],
  SPEED='frozen high-entropy open_books panel, repeat',single_chain=True,measurement='natural, fresh paired AR per GPU, one run per method, model and input')))
 for f,b in calc.summarize(data,arms,STATS['bootstrap']).items():add(f,b)
 add('CHECKSUMS.sha256',''.join(f'{calc.sha(out/f)}  {f}\n'for f in sorted(names)).encode())
 subprocess.run([sys.executable,'-B',str(out/'recompute.py')],cwd=out,check=True)
 archive=root/(PREFIX+'.zip')
 if not archive.is_file():
  tmp=root/(PREFIX+'.zip.part')
  with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=6)as z:
   for f in sorted(names):z.write(out/f,PREFIX+'/'+f)
  tmp.replace(archive)
 check_zip(root)
 put(root/'DONE.json',dict(requests=len(data),ar=896,models=2,methods=len(arms),main=7168,supplementary=896,per_gpu=4032,speculative_matches=7168,bundle=calc.sha(archive),verified=True,report=digest(out/'REPORT.md')))
 print((out/'REPORT.md').read_text())
def check_zip(root):
 out=root/'tables'
 files={v.split('  ',1)[1] for v in (out/'CHECKSUMS.sha256').read_text().splitlines()}|{'CHECKSUMS.sha256'}
 with zipfile.ZipFile(root/(PREFIX+'.zip'))as z:
  need(sorted(z.namelist())==sorted(PREFIX+'/'+v for v in files),'archive contents')
  for f in files:
   h=hashlib.sha256()
   with z.open(PREFIX+'/'+f)as stream:
    for part in iter(lambda:stream.read(1<<20),b''):h.update(part)
   need(h.hexdigest()==calc.sha(out/f),'archive mismatch')
def verify_done(root):
 d=rd(root/'DONE.json')
 need(d['verified'] and d['requests']==896*d['methods']==8064 and d['ar']==896 and d['main']==7168 and d['supplementary']==896 and d['speculative_matches']==7168 and d['bundle']==calc.sha(root/(PREFIX+'.zip')),'completion')
 need(d['report']==digest(root/'tables/REPORT.md'),'report integrity')
 check_zip(root)
 private=[]
 for s in SCOPES:
  scope=root/s
  private.extend(check_records(scope))
  need(rd(scope/'COMPLETED.json')['audit']==digest(scope/'audit_raw.json'),'raw ledger')
 need(csvbytes(private)==(root/'tables/requests.csv').read_bytes(),'archive differs from raw ledgers')
 need(digest(PACK/'jobs.csv')==digest(root/'tables/jobs.csv'),'plan')
 subprocess.run([sys.executable,'-B',str(root/'tables/recompute.py')],cwd=root/'tables',check=True)
if __name__=='__main__':
 verify()
 verify_done(Path(sys.argv[1]).resolve())
 print('PASS raw receipts, exact archive and report',flush=True)
