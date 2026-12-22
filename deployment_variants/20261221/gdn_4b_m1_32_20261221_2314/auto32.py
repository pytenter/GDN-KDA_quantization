from launch32 import *
import validation as v
from collections import Counter
def checkreq(x,rs,formal):
 assert x['first_tokens']==1 and x['packets'][0]==[1,x['first_packet']]
 assert x['limit']==(4096 if formal else 96)
 assert x['packets'][-1][0]==len(x['ids'])
 assert all(y[0]>z[0] and y[1]>=z[1] for z,y in zip(x['packets'],x['packets'][1:]))
 for t in (256,512,1024,2048,4096):
  if x['output_tokens']>=t:assert x['milestones'][str(t)]==next(z for z in x['packets'] if z[0]>=t)
 if x['method']=='ar':return
 for y in rs:
  k=y['k'];m=x['method'];dec=y['decisions'];a=y['actions']
  assert y['graph'] and y['draft_graph_steps']==k-1==sum(y['bursts']) and y['verify_width']==k+1
  if formal:assert 'timeline' not in y and 'argmax' not in y
  if m in ('linear11','svip-tuned'):
   assert dec==list(range(1,len(dec)+1)) and a==[-1]*(len(dec)-1)+[k]
   assert len(a)==len(dec)>0 and len(dec)<=14
   if m=='linear11':assert k==len(dec)+1
   else:assert k==len(dec) or (k==15 and len(dec)==14)
   if not formal:assert len(y['checked_actions'])==len(dec)
  else:assert k==int(m[5:]) and not a and not dec
def audit(i,tag):
 name=tag+str(i);folder=Path('out')/name
 q=rd(folder/'manifest.json');plan=rd('plans/'+name+'.sources')
 assert q['gpu_uuid']==rd(Path(os.environ['A'])/f'out/confirmAR{i}/manifest.json')['gpu_uuid']
 assert q['kmax']==15 and q['cap']==plan['limit'] and q['seed']==1
 assert q['controller']==sha('config.json') and q['code_sha256']==sha('src/online3.py')
 assert q['executions']==[[k,m,0]for k,m in names(i,tag)]
 for k,h in plan['hashes'].items():assert sha(k)==h,k
 phy=rd(folder/'physical.json')
 assert phy['buffers']['temporal']['dtype']=='torch.float32' and phy['state_kv_dtype']=='torch.bfloat16' and phy['ring_length']==32
 if tag in ('test32','presp'):
  assert rd(folder/'draft_kv.json')['dtype']=='torch.bfloat16' and len(rd(folder/'mtp_check.json'))==15
  assert rd(folder/'mtp_check.json')==rd(Path(os.environ['A'])/'out/qual4spec0/mtp_check.json')
  g=rd(folder/'captures.json');assert g['target']==32 and g['extend']==g['widths']==list(range(2,17))
  assert rd(folder/'action-parity.json')['passed']
 c=v.cases(tag,i);assert len(c)==len(names(i,tag))
 for x,rs in c.values():checkreq(x,rs,tag in ('ar32','test32'))
 return c
def gate():
 s=Counter()
 for i in [0,1]:
  for t in ('prear','presp'):audit(i,t)
  lab='presp'+str(i);folder=Path('out')/lab
  assert rd(folder/'eager-graph.json')['pass_all'] and rd(folder/'switches.json')['passed']
  s+=v.validate0(i,'prear','presp')
  for (_,m),(x,rs)in v.cases('presp',i).items():
   s['m1_checks' if m=='linear11' else 'svip_checks']+=sum(len(y.get('checked_actions',[]))for y in rs)
   s['entropy']+=sum(y.get('svip_checked',0)for y in rs)
 assert min(s[t]for t in ['flush','first','partial','full','wrap','m1_checks','svip_checks','entropy'])>0,s
 dump('gate32.json',dict(counts=s,passed=True))
 print('qualification',s,flush=True)
def card(i):
 f=open(f'ops/launch{i}.lock','w');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
 for tag in ('ar32','test32'):
  for attempt in range(4):
   try:call(i,tag);break
   except RuntimeError as e:
    bad=list(Path('out',tag+str(i)).glob('*.divergence.json'))
    print('warning',e,attempt,len(bad),flush=True)
    if bad or attempt==3:raise
    time.sleep(40*(attempt+1))
  c=audit(i,tag)
  if tag=='ar32':ref=c
  else:
   for (k,m),row in c.items():v.compare(ref[(k,'ar')],row)
 print('card validated',i,flush=True)
def run():
 f=open('ops/supervise.lock','w');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
 while not all(Path(f'ops/presp{i}.done').exists() for i in range(2)):
  for i in range(2):
   if not Path(f'ops/presp{i}.done').exists() and not subprocess.run(['tmux','has-session','-t',f'=q32pre{i}'],capture_output=True).returncode==0:
    if not Path(f'ops/presp{i}.done').exists():raise RuntimeError(('preflight stopped',i))
  time.sleep(4)
 gate()
 procs=[subprocess.Popen([sys.executable,'-Bu','auto32.py',str(i)],stdout=open(f'ops/card{i}.txt','a'),stderr=subprocess.STDOUT)for i in [0,1]]
 exits=[p.wait()for p in procs]
 assert exits==[0,0],exits
 dump('COMPLETE.json',dict(ar=32,spec=192,matched=192,exit=exits,finished=time.time()))
 print('PASS 224')
if __name__=='__main__':
 if len(sys.argv)>1:card(int(sys.argv[1]))
 else:run()

