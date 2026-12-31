"""User-authorized scheduling supplement. No inference, decision, or scoring changes.
Run only when the original driver has left the same unfinished stage after idle timeout.
Runs only previously unstarted 4B groups via original engine.sh, never publishes a
stage receipt. launch.sh resume remains responsible for all stages and scoring.
"""
import os,sys,time,fcntl,socket,json,threading,subprocess
from pathlib import Path
kit=Path.cwd()
sys.path.insert(0,str(kit))
import worker as W, suite as S, staging, cli
from suite import need,sha,load,write
from staging import rd
root=Path(os.environ['RUN']).resolve()
ph=sys.argv[1]
need(__debug__ and S.PANEL=='fast' and ph in ('07_tau','09_retest'),'invalid phase')
site=rd(root/'site.json')
py=sys.executable
stamp=rd(root/'identity.json')
run=sha(root/'identity.json')
need(stamp['root']==str(root) and stamp['site']==sha(root/'site.json') and site['package']==sha(kit/'SHA256SUMS'),'manifest mismatch')
need(stamp['coordinator']==sha(kit/'suite.py') and stamp['worker']==sha(kit/'worker.py') and site['python']==py,'source drift')
need(site['devices']==stamp['devices']==S.devices() and site['plan']==stamp['plan']==S.DIGEST,'binding')
need(site['port']==int(os.environ['DL_PORT']),'port mismatch')
need(not (root/'QUEUE_AUDITED.json').exists() and not (root/ph/'audited.json').exists(),'completed')
need((root/'00_qual/audited.json').exists() and (ph=='07_tau' or (root/'07_tau/audited.json').exists()),'prior audit')
need(not any((root/'deploy').rglob('*.divergence.json')),'divergence')
q=S.check()
plan=S.qualify(ph,q,rd(root/'shortlist.json')['candidates'] if ph=='09_retest' else None)
warm={m:rd(root/'deploy'/m/'warm.json') for m in ['9B','4B']}
def gate(g):
 # 4B observed 14364 MiB. Reserve at least an extra 3 GiB. Check true free MiB.
 def query(what):
  return subprocess.check_output(['nvidia-smi','-i',g,'--query-'+what,'--format=csv,noheader,nounits'],text=True).strip()
 stable=0
 while stable<2:
  identity,free,util=[x.strip() for x in query('gpu=uuid,memory.free,utilization.gpu').split(',')]
  need(identity==os.environ['DL_UUID']==site['devices'][int(g)],'card reassigned')
  n=len(query('compute-apps=pid').splitlines())
  ok=int(free)>=17436
  for step in (0,10):
   with socket.socket() as s:
    try:s.bind(('127.0.0.1',site['port']+int(g)+step))
    except OSError:ok=False
  print(time.strftime('%F %T'),'4B gate',g,'other processes',n,'free MiB',free,'GPU %',util,'ready',ok,flush=True)
  stable=stable+1 if ok else 0
  if stable<2:time.sleep(3 if ok else 20)
def sub(g,inspect=False):
 jobs=root/ph/('gpu'+g+'.csv');result=root/ph/('gpu'+g+'.done.csv')
 rows=[r for r in plan if r['gpu']==g];need(load(jobs)==rows,'queue mismatch')
 need(ph=='09_retest','retest only')
 need(sha(root/'07_tau/audited.json')==rd(root/'shortlist.json')['source'],'selection digest')
 pending=0
 for m,tag,ref,mode,cap,t,part in W.plans(rows,warm):
  w=root/'deploy'/m;out=w/'out'/tag;p=w/'plans'/(tag+'.json')
  if m=='9B' and tag.startswith('09_retest-dev_speed-'):
   need(len(part)==64 and not (out/'complete.json').exists(),'deferred 9B group')
   need(not list((out/'requests').glob('*.json')),'9B request receipts should be empty')
   need('OutOfMemoryError' in (root/'logs'/(m+'-'+tag+'.log')).read_text(),'expected pre-receipt OOM')
   continue
  if (out/'complete.json').exists():
   need(not pending,'non-contiguous completion')
   if not inspect:W.work(root,part,site,run,allow=False)
   continue
  need(m=='4B' and not result.exists(),'not an unstarted 4B group')
  log=root/'logs'/(m+'-'+tag+'.log')
  need(not log.exists() and not out.exists(),'prior attempt needs review')
  pending+=len(part)
  if inspect:
   print('unstarted',g,tag,len(part));continue
  need(sha(w/'engine.sha256')==site['models'][m]['engine'] and sha(root/'private/messages.jsonl')==site['messages'],'deployment drift')
  write(p,{tag:t})
  ctx=dict(os.environ,DL_MODEL_PATH=site['models'][m]['path'],DL_PLAN_SHA=sha(p),DL_PY=py)
  gate(g)
  cmd=['bash',str(kit/'engine.sh'),m,tag,ref,ph,mode,cap]
  print(g,m,tag,len(part),'shared4_run',flush=True)
  with log.open('x') as handle:
   print(time.strftime('%F %T'),tag,0,file=handle,flush=True)
   proc=subprocess.run(cmd,env=ctx,stdout=handle,stderr=subprocess.STDOUT)
   print(time.strftime('%F %T'),'exit',proc.returncode,file=handle,flush=True)
  need(proc.returncode==0,'engine exit, inspect before continuing')
  verified=W.work(root,part,site,run,allow=False)
  need(len(verified)==len(part),'receipt coverage')
  print(time.strftime('%F %T'),g,tag,len(part),'proof and token checks passed',flush=True)
 return pending
if sys.argv[2]=='inspect':
 print('4B pending only:',sum(sub(g,True)for g in '01'))
elif sys.argv[2]=='worker':
 g=os.environ['DL_GPU']
 need(os.environ['DL_RUN_TAG']==run and os.environ['CUDA_VISIBLE_DEVICES']==os.environ['DL_UUID']==site['devices'][int(g)],'affinity')
 sub(g)
else:
 need(sys.argv[2]=='share','mode')
 locks=[]
 for name in ['.launch.lock','.coordinator']:
  f=(root/name).open('r+');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);locks.append(f)
 pending=sum(sub(g,True) for g in '01')
 need(pending>0,'nothing to dispatch')
 print(time.strftime('%F %T'),'user authorized shared 4B only, supplemental schedule SHA256',sha(Path(__file__)),flush=True)
 import selftest
 selftest.main()
 staging.stage(root)
 need(sha(root/'site.json')==stamp['site'],'changed site')
 stop=threading.Event()
 sampler=threading.Thread(target=cli.telemetry,args=(root,stop),daemon=True);sampler.start()
 procs=[]
 try:
  for i in range(2):
   g=str(i);dev=site['devices'][i]
   ctx=dict(os.environ,CUDA_VISIBLE_DEVICES=dev,DL_GPU=g,DL_UUID=dev,DL_PHASE=ph,
            DL_ROOT=str(root),DL_SITE=str(root/'site.json'),DL_RUN_TAG=run,DL_JOBS=str(root/ph/('gpu'+g+'.csv')),
            DL_RESULTS=str(root/ph/('gpu'+g+'.done.csv')))
   procs.append(subprocess.Popen([py,'-B','-u',str(Path(__file__).resolve()),ph,'worker'],env=ctx))
  codes=[p.wait() for p in procs];need(not any(codes),'shared4 worker fails '+str(codes))
 finally:
  for p in procs:p.wait()
  stop.set();sampler.join(timeout=25)
 need(sum(sub(g,True) for g in '01')==0,'missing groups')
 print(time.strftime('%F %T'),'all missing 4B groups complete, returning control to original resume',flush=True)
