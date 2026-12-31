import os,sys,csv,json,hashlib,time,subprocess,fcntl,socket,threading,datetime
from pathlib import Path as P
root=P.cwd();g=sys.argv[1];i=int(g);m=['9B','4B'][i];w=root/'deploy'/m;file=root/"src"
old=P(os.environ['PREV_RUN'])
rd=lambda f:json.loads(f.read_bytes())
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
s=rd(root/'seal.json');site=rd(old/'site.json');uid=site['devices'][i];assert s['devices']==site['devices']
lock=(root/('g'+g+'.lock')).open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
assert m in ('4B','9B')and sha(w/'engine.sha256')==s['code'][m][2]
for n,h in s['files'].items():assert sha(file/n)==h
def query(what,which='gpu'):
 return subprocess.check_output(['nvidia-smi','-i',g,'--query-'+which+'='+what,'--format=csv,noheader,nounits'],text=True).strip()
def waitfree():
 while True:
  assert query('uuid')==uid
  if not query('pid','compute-apps') and int(query('memory.used'))<600 and int(query('utilization.gpu'))<10:
   for port in [int(os.environ['DL_PORT'])+i,int(os.environ['DL_PORT'])+i+10]:
    with socket.socket() as sk:sk.bind(('localhost',port))
   return
  print('waiting for free GPU',g,flush=True);time.sleep(20)
def monitor():
 with (root/'logs'/('gpu'+g+'.csv')).open('a',buffering=1)as f:
  while True:
   try:
    vals=query('power.draw,clocks.sm,clocks.mem,utilization.gpu,temperature.gpu,memory.used,pstate')
    n=len(query('pid','compute-apps').splitlines())
    print(time.time(),stage,vals,n,os.getloadavg()[0],sep=',',file=f)
   except Exception:print('telemetry error',flush=True)
   time.sleep(4)
stage='start';threading.Thread(target=monitor,daemon=True).start()
for tag,ref,mode,cap,num in s['stages'][m]:
 stage=tag;dest=w/'out'/tag;plan=w/'plans'/(tag+'.json')
 if not (dest/'complete.json').exists():
  assert not dest.exists()
  waitfree()
  env=dict(os.environ,DL_GPU=g,DL_UUID=uid,CUDA_VISIBLE_DEVICES=uid,DL_ROOT=str(root),DL_MODEL_PATH=site['models'][m]['path'],DL_RUN_TAG=sha(root/'seal.json'),DL_PY=site['python'],DL_PLAN_SHA=sha(plan))
  print(datetime.datetime.now().isoformat(),m,tag,num,'START',flush=True)
  with (root/'logs'/(m+'-'+tag+'.log')).open('xb')as f:
   subprocess.run(['bash',str(file/'engine.sh'),m,tag,ref,'v2',mode,cap],env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
 assert rd(dest/'complete.json')['requests']==num and rd(dest/'manifest.json')['gpu_uuid']==uid
 assert len(list((dest/'requests').glob('*.json')))==num
 if mode=='ar':
  a=list((dest/'ar_trace').glob('*.json'));assert len(a)==num//4 and all('ar_graph+' in [x[0]for x in rd(f)[0]['times']]for f in a)
 else:
  expected={rd(f)['rid'] for f in (dest/'requests').glob('*.json') if rd(f)['repeat']==0}
  assert len(expected)==num//4
  actual={f.stem for f in (dest/'rounds').glob('*:0.json') if ':warm-' not in f.name}
  assert expected==actual
  for rid in expected:
   f=dest/'rounds'/(rid+'.json')
   for z in rd(f):
    tags={x[0] for x in z['times']}
    assert {'target_verify_graph+','draft_extend_graph+','prepare+'}<=tags,tags
    if z['method']in ('extraB','extraD') and z['k']<15:assert z['extra_checked']
 if not (dest/'accepted.json').exists():(dest/'accepted.json').write_text(json.dumps(dict(verified=True,n=num,tag=tag)))
 print(datetime.datetime.now().isoformat(),m,tag,'PASS',flush=True)
print(m,'DONE',flush=True)
