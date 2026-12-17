"""Run only after fetch, extraction and completion. Re-validate all stages using private evidence."""
import study,sys,subprocess,zipfile,tempfile,os,re,platform,gzip
from study import *
assert read(W/'state.json')['event']=='queue_complete'
v=read(W/'tasks.json');hardware={};logs=W/'logs'
frozen=read(R/'hashes.json')
assert frozen['protocol']==controlhash()
for file,h in frozen['files'].items():assert sha(W/file)==h
assert all((W/f).read_bytes()==(logs/f).read_bytes()for f in ['tasks.json','old.json','state.json','journal.jsonl'])
for line in (logs/'controller-v2.sha256').read_text().splitlines():
 h,n=line.split();assert sha(D/n)==h
config=read(W/'new-test.json');tok=read(W/'input-tokens.json')
assert len(config['prompts'])==len(tok)==len(FOLDS)==64
panel=[]
for t in config['prompts']:
 k=t['key'];f=FOLDS[k];assert digest(tok[k]['input_ids'])==f['input_sha256']==t['input_sha256']
 assert len(tok[k]['input_ids'])==f['length']==t['prompt_tokens']
 assert f['source_id']==t['source_id'] and f['prompt_id']==t['prompt_id']
 panel.append(dict(key=k,**f,text_sha256=t['text_sha256']))
save('panel',panel)
checklist=[]
for g in ['speed32','speed8']:
 meta=divergence(g)
 # The server's transient old.json is replaced for the next band. Derive the exact per-band list from the sealed originals.
 def derive(p):
  if p==W/'old.json':return meta
  return read(p)
 study.read=derive
 assert read(logs/'choices'/g)==read(R/f'{g}_chosen.json')
 for job in sorted((W/'out').glob(g+'-*')):
  n=job.name;t=v[n]
  assert (logs/(n+'.rc')).read_text().strip()=='0'
  a=audit(job,t,controlhash());assert a==read(job/'checked.json')
  m=read(job/'manifest.json');d=t['device'];assert hardware.setdefault(d,m['gpu_uuid'])==m['gpu_uuid']
  for s in (job/'SEALED').read_text().splitlines():
   h,q=s.split(None,1);assert sha(job/q)==h
  checklist.append(dict(job=n,**a,seal=sha(job/'SEALED'),status='verified'))
assert len(hardware)==len(set(hardware.values()))==2 and len(checklist)==28
save('checks',checklist)
m=read(dest('speed32','hi',0)/'manifest.json');args=m['argv'][:]
for flag,val in [('--model-path','Qwen/Qwen3.5-9B'),('--speculative-draft-model-path','Qwen/Qwen3.5-9B'),('--host','<local>'),('--port','<service>'),('--encoder-bootstrap-port','<bootstrap>')]:
 args[args.index(flag)+1]=val
z=dict(id=W.name,local_head='661aa79a7c4fa2cb0111a2b64b2b7d6b6106e00a',public_reference='0daa458440ec05e6823bcab3e932e925608a8c5d',parent=read(R/'methods.json')['original'],protocol=controlhash(),launcher=sha(D/'controller-v2.sha256'),inputs_sha256=sha(R/'panel.csv'),argv_redacted=args,devices=2,independent_TP=1,batch=1,actual_depths=list(range(1,16)),verify='k+1',kv='BF16',target='FP32',whole_history=True,thinking=False,greedy=True,limit=4096,eos=list(EOS),template='frozen input IDs of original high entropy split',bootstrap=10000,bootstrap_unit='prompt',seed_folds=446,**{i:m[i]for i in ('model','gpu','kmax','seed','sglang','torch','cuda','triton','ring','code_sha256','controller')})
z.update(private_files=len(frozen['files']),source_hashes='hashes.json',controller_history='panel-v2.patch',env_postprocessing=platform.python_version(),archives_expected_jobs=len(checklist))
write(R/'run_manifest.json',z)
times={}
for line in (logs/'times.txt').read_text().splitlines():
 path,c,e=line.split();times[path]=(int(c),int(e))
res=list(csv.DictReader((R/'resource.csv').open()))
assert len(res)==28
for x in res:
 n=x['job'];begin,end=times[n+'.log'][0],times[n+'.rc'][1]
 if not x['wall_s']:x['wall_s']=end-begin;x['clock']='log_creation_to_rc_seconds'
 else:x['clock']='owner_launch_exit'
 x.update(begin_utc=begin,end_utc=end,accepted=1)
save('resource',res)
failed=[]
for d in [0,1]:
 n=f'failed/panel-v1/speed32-smoke-{d}-0'
 assert 'FileNotFoundError' in (logs/(n+'.log')).read_text()
 failed.append(dict(device=d,job=Path(n).name,phase='smoke',rc=(logs/(n+'.rc')).read_text().strip(),reason='old.json parent lookup, before first request',recorded_requests=0,wall_s=times[n+'.rc'][1]-times[n+'.log'][0],retry='panel-v2',status='recovered',log_sha=sha(logs/(n+'.log'))))
save('failures',failed)
billed=sum(float(x['wall_s'])for x in res);t0=min(int(x['begin_utc'])for x in res);t1=max(int(x['end_utc'])for x in res)
write(R/'resource_summary.json',dict(completed_jobs=len(res),earliest_log_utc=t0,last_rc_utc=t1,elapsed_h=(t1-t0)/3600,process_gpu_h=billed/3600,failed_process_hours=sum(x['wall_s']for x in failed)/3600,peak_mib=max(int(x['peak_mib'])for x in res),sealed_bytes=sum(int(x['disk_B'])for x in res),jobs_per_phase=dict(collections.Counter(x['phase']for x in res)),billing='unknown'))
print('verified every stage',len(res))
