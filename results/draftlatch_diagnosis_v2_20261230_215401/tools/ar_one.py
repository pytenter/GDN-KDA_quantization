"""One separate 4B rep0 on the already paired GSM input. No throughput result. Run only after main checkrc1=0."""
import os,sys,shutil,subprocess,json,difflib,hashlib,csv,statistics,fcntl
from pathlib import Path as P
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,v):p.write_text(json.dumps(v,indent=1))
def apply(p,src,dest):
 assert sha(p)==sha(src)
 a=p.read_text();b=a
 for old,new in dest:
  assert b.count(old)==1,old
  b=b.replace(old,new)
 compile(b,p.name,'exec')
 with (base/'component.diff').open('a') as f:f.writelines(difflib.unified_diff(a.splitlines(True),b.splitlines(True),fromfile='a/'+p.name,tofile='b/'+p.name))
 p.write_text(b)
root=P.cwd(); old=P(os.environ['PREV_RUN']);src=root/'deploy/4B'
assert (root/'checkrc1').read_text().strip()=='0' and (src/'out/long-SD/accepted.json').exists()
lock=open(root/'g1.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
site=read(old/'site.json');seal=read(root/'seal.json')
assert sha(src/'engine.sha256')==seal['code']['4B'][2]
subprocess.run(['sha256sum','--quiet','-c','engine.sha256'],cwd=src,check=True)
base=root/sys.argv[1];assert base.parent==root and not base.exists()
ss=lambda *args:subprocess.check_output(['nvidia-smi','-i','1',*args,'--format=csv,noheader,nounits'],text=True).strip()
uid=site['devices'][1];assert uid==ss('--query-gpu=uuid')==seal['devices'][1]
assert not ss('--query-compute-apps=pid') and int(ss('--query-gpu=memory.used'))<600 and int(ss('--query-gpu=utilization.gpu'))<10
w=base/'deploy/4B';w.mkdir(parents=True)
for f in ['selected.pt','frozen.json','folds.json','warm.json','new-test.json','input-tokens.json']:shutil.copyfile(src/f,w/f)
shutil.copytree(root/'private',base/'private')
shutil.copytree(src/'src',w/'src')
for d in ['triton','nv']:
 p=root/'cache/1/4B'/d
 if p.exists():shutil.copytree(p,base/'cache/1/4B'/d)
(w/'out').mkdir();(w/'plans').mkdir()
# Pure host clock markers in one isolated AR replay. No new CUDA operation or sync.
rid='early:speed8:GSM-412-t1:ar:0.json'
job=read(src/'plans/first-AR.json')['first-AR']
job['jobs']=[a for a in job['jobs']if a[1]=='ar' and a[2]==0];assert len(job['jobs'])==1
job['meta']={k:v for k,v in job['meta'].items()if k.endswith(':ar:0')}
plan=w/'plans/armeta.json';save(plan,dict(armeta=job))
snippet="""
 import inspect, textwrap, hashlib
 import sglang.srt.layers.attention.hybrid_linear_attn_backend as h
 from sglang.srt.model_executor.runner.decode_cuda_graph_runner import DecodeCudaGraphRunner
 assert hashlib.sha256(Path(h.__file__).read_bytes()).hexdigest()=='d3fa4f08292c50c6a6a4b81acc19edb2dddd8b217a22a4389b65e12635a64886'
 def cpu_stage(name):
  if cur[0] is not None:
   t=(now()-R.origin[1])/1000
   cur[0].setdefault('cpu_steps',[]).append([name,t])
 def cpu_wrap(cls,attr,tag):
  fn=getattr(cls,attr)
  @wraps(fn)
  def call(*a,**kw):
   cpu_stage(tag+'+')
   try:return fn(*a,**kw)
   finally:cpu_stage(tag+'-')
  setattr(cls,attr,call)
 raw=textwrap.dedent(inspect.getsource(h.MambaAttnBackendBase._replay_metadata))
 tags=dict(ff='force_flush_dev = ff_mask.to(',index='valid_slots = slots[valid_mask]',dedup='uniq_slots, inv = torch.unique(',pick='next_for_valid = next_pos[valid_mask]',update='write_pos_buf[uniq_slots] = new_vals')
 lines=[]
 for line in raw.splitlines(True):
  indent=' '*(len(line)-len(line.lstrip()))
  k=next((k for k,v in tags.items() if line.strip().startswith(v)),None)
  if k is not None:
   assert line.rstrip().endswith((')','s',']')),k
   lines.extend([indent+'cpu_stage('+repr(k+'+')+')'+chr(10),line,indent+'cpu_stage('+repr(k+'-')+')'+chr(10)])
  else:lines.append(line)
 assert sum('cpu_stage('in l for l in lines)==10
 ns=dict(vars(h),cpu_stage=cpu_stage)
 exec(compile('from __future__ import annotations'+chr(10)+''.join(lines),'<isolated-host-clock>','exec'),ns)
 h.MambaAttnBackendBase._replay_metadata=ns['_replay_metadata']
 cpu_wrap(h.MambaAttnBackendBase,'_replay_metadata','metadata')
 cpu_wrap(DecodeCudaGraphRunner,'load_batch','load')
"""
apply(w/'src/v2probe.py',src/'src/v2probe.py',[(' oldrun=Scheduler.run_batch',snippet+' oldrun=Scheduler.run_batch')])
(w/'engine.sha256').write_text(''.join(sha(f)+'  '+str(f.relative_to(w))+'\n'for f in sorted(w.rglob('*'))if f.is_file() and 'out'not in f.relative_to(w).parts))
env=dict(os.environ,DL_GPU='1',DL_UUID=uid,CUDA_VISIBLE_DEVICES=uid,DL_ROOT=str(base),DL_MODEL_PATH=site['models']['4B']['path'],DL_RUN_TAG=sha(w/'engine.sha256'),DL_PY=site['python'],DL_PLAN_SHA=sha(plan))
print('4B one diagnostic started',flush=True)
with (base/'engine.log').open('xb')as f:
 subprocess.run(['bash','src/engine.sh','4B','armeta','armeta','v2','ar','1024'],env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
p=w/'out/armeta';q=src/'out/first-AR'
assert read(p/'manifest.json')['gpu_uuid']==uid and read(p/'complete.json')['passed']
a=read(p/'requests'/rid);b=read(q/'requests'/rid)
for c in ['ids','input_sha256','finish','verify_count','output_tokens']:assert a[c]==b[c]
rs=read(p/'ar_trace'/rid);assert len(rs)>=a['decode_tokens']
checks=[]
for i,r in enumerate(rs[:a['decode_tokens']]):
 assert r['graph']
 e=dict(r.get('cpu_steps',[]));assert len(e)==len(r.get('cpu_steps',[]))
 points={k:(x,y,t)for k,x,y,t,s in r['times']}
 out=dict(step=i,start_us=points['forward+'][0],graph_cpu=points['ar_graph+'][0],graph_gpu=points['ar_graph+'][2],sample_done_gpu=points['sample-'][2],previous_sample_gpu=checks[-1]['sample_done_gpu']if i else '',cal_a=r['cal'][0],cal_b=r['cal'][1])
 for k in 'load metadata ff index dedup pick update'.split():
  out[k+'_start']=e.get(k+'+','');out[k+'_end']=e.get(k+'-','')
 checks.append(out)
with (base/'ar_meta.csv').open('w',newline='')as f:
 c=csv.DictWriter(f,fieldnames=list(checks[0]));c.writeheader();c.writerows(checks)
result=dict(model='4B',input_id=5,standalone_ar_probe=True,steps=len(checks),output_matches=True,sha=sha(base/'ar_meta.csv'),patch=sha(base/'component.diff'))
save(base/'proof.json',result);print('verified',len(checks),'cpu markers',sorted(e))
