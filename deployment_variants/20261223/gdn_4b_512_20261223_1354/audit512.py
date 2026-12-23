import os, sys, csv, subprocess, time, fcntl, math, shutil, collections, json
from pathlib import Path
from jobs4 import go,rd,dump,Q,sha
import validation as v
from collections import Counter
last=Path(os.environ['LAST'])
def rows(p):
 with open(p,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
jobs=rows('plan/jobs_512.csv')
controls=rows('plan/controls_24.csv')
def queue(i,tag):
 return [r for r in (jobs if tag=='formal' else controls) if int(r['gpu'])==i and r['stage']==tag]
def names(i,tag):
 if tag=='qual':
  key=['v3-speed8-109','he-speed32-28'][i]
  return [(key,m)for m in ['fixed'+str(k)for k in range(1,16)]+['linear11','svip-tuned','svip-h16'if not i else 'svip-h24','linearM211','v3','dv','specpp']]
 j=queue(i,tag)
 assert len(j)==(256 if tag=='formal' else 6)
 assert [int(z['card_sequence']) for z in j]==list(range(7 if tag=='post'else 1,(7 if tag=='post'else 1)+len(j)))
 return [(r['key'],r['method'])for r in j]
def oldcases(tag,i):
 wd=os.getcwd()
 try:
  os.chdir(last)
  return v.cases(tag,i)
 finally:os.chdir(wd)
def pattern(rs):return [(y['k'],y['accepted'],y['after']-y['before'])for y in rs]
def checkreq(x,rs,formal):
 assert x['first_tokens']==1 and x['packets'][0]==[1,x['first_packet']]
 assert x['limit']==(4096 if formal else 96)
 assert x['packets'][-1][0]==len(x['ids'])
 assert all(y[0]>z[0] and y[1]>=z[1] for z,y in zip(x['packets'],x['packets'][1:]))
 for t in (256,512,1024,2048,4096):
  if x['output_tokens']>=t:assert x['milestones'][str(t)]==next(z for z in x['packets'] if z[0]>=t)
 assert len(rs)==x['rounds']==x['verify_count']-x['non_emitting_rounds']
 assert x['first_packet']==x['start']+x['ttft'] and abs(x['decode_seconds']+x['ttft']-x['seconds'])<1e-6
 gamma,smooth=.6,None
 for y in rs:
  k=y['k'];m=x['method'];dec=y['decisions'];a=y['actions']
  assert y['graph'] and y['draft_graph_steps']==k-1==sum(y['bursts']) and y['verify_width']==k+1
  assert y['wall_ns']>0 and y['sync_ns']>=0
  if formal:assert 'timeline' not in y and 'argmax' not in y
  if m.startswith('fixed'):
   assert k==int(m[5:]) and not a and not dec and y['bursts']==[k-1] and y['sync_ns']==0
   continue
  assert len(a)==len(dec)>0 and len(a)<=14 and a[-1]==k
  assert dec[0]==(2 if m=='specpp'else 1) and all(b<0 and l-b==j for b,l,j in zip(a,dec,dec[1:]))
  if m!='v3':
   assert dec==list(range(dec[0],dec[-1]+1)) and a[:-1]==[-1]*(len(a)-1)
   if m.startswith('linear'): assert k==len(dec)+1
   else:assert k==dec[-1] or (k==15 and dec[-1]==14)
  if m=='dv':
   assert abs(y['gamma']-gamma)<1e-12 and y['smooth']==smooth
   if not formal:
    assert len(y['dv_audit'])==len(dec)
    assert a==[j if p<gamma else 15 if j==14 else -1 for p,j in zip(y['dv_audit'],dec)]
   rate=y['accepted']/k
   smooth=rate if smooth is None else .5*smooth+.5*rate
   gamma=.9*gamma+.1*(gamma+(.01 if smooth<=.9 else -.01))
  elif not formal and m=='specpp':
   assert len(y['spec_audit'])==len(dec)
   for rec,j in zip(y['spec_audit'],dec):
    assert rec[:3]==[j,y['candidates'][j-1],y['candidates'][j]]
  elif not formal:
   assert [z[:2] for z in y['checked_actions']]==[list(z)for z in zip(dec,a)]
def audit(i,tag):
 qual=tag=='qual'; name=tag+str(i);folder=Path('out')/name
 q=rd(folder/'manifest.json');plan=rd('plans/'+name+'.sources')
 orig=rd(last/f'out/test32{i}/manifest.json')
 for k in ('gpu_uuid','sglang','cuda','torch','triton','argv','model','ring','seed','natural_stop','kmax','dispatch','policy','features'):
  assert q[k]==orig[k],k
 assert q['p0']['fix']=='aligned2' and q['cap']==plan['limit'] and q['controller']==sha(folder/'controller.json') and rd(folder/'controller.json')==rd('frozen.json') and q['code_sha256']==sha('src/online3.py')
 assert q['executions']==[[k,m,0]for k,m in names(i,tag)]
 for k,h in plan['hashes'].items():assert sha(k)==h,k
 phy=rd(folder/'physical.json')
 assert phy['buffers']['temporal']['dtype']=='torch.float32' and phy['state_kv_dtype']=='torch.bfloat16' and phy['ring_length']==32
 assert rd(folder/'draft_kv.json')['dtype']=='torch.bfloat16' and len(rd(folder/'mtp_check.json'))==15
 assert rd(folder/'mtp_check.json')==rd(last/f'out/test32{i}/mtp_check.json')
 g=rd(folder/'captures.json');assert g['target']==32 and g['extend']==g['widths']==list(range(2,17))
 assert rd(folder/'graphs.json')==rd(last/f'out/test32{i}/graphs.json')
 route=rd(folder/'target-path.json')
 assert route['route']=='grouped' and route['partial_dtype']=='torch.float32' and route['split_count']==32
 assert rd(folder/'action-parity.json')['passed']
 assert rd(folder/'predictor512.json')==dict(**rd('frozen.json')['paper'],carry_dim=2560,start=2,graph=True)
 c=v.cases(tag,i);assert len(c)==len(names(i,tag))
 ref=oldcases('prear'if qual else 'ar32',i)
 for (k,m),(x,rs)in c.items():
  checkreq(x,rs,not qual);v.compare(ref[k,'ar'],(x,rs))
 return c
def cpu_spec(folder,rr):
 import numpy as np,torch
 torch.set_num_threads(1)
 cfg=rd('frozen.json')['paper']
 h=torch.load('selected.pt',weights_only=True,map_location='cpu')
 z=torch.frombuffer(bytearray((folder/'carry-check.bf16').read_bytes()),dtype=torch.bfloat16).reshape(-1,2560).float()
 assert torch.isfinite(z).all()
 for _ in range(cfg['D']):z=z+torch.nn.functional.silu(torch.nn.functional.linear(z,h['res.weight'],h['res.bias']))
 probs=torch.nn.functional.linear(z,h['out.weight'],h['out.bias']).softmax(-1)[:,1].numpy()
 j=0;delta=0.
 for y in rr:
  p=np.float32(1);pgraph=np.float32(1)
  for (m,_,__,prob,acc,stop),act in zip(y['spec_audit'],y['actions']):
   delta=max(delta,abs(prob-probs[j]))
   p=np.float32(p*probs[j]);pgraph=np.float32(pgraph*np.float32(prob));j+=1
   assert abs(pgraph-acc)<2e-6 and int(np.float32(1)-p>cfg['h'])==stop==int(np.float32(1)-pgraph>cfg['h'])
   assert act==(m if stop else 15 if m==14 else -1)
 assert 0<j<=len(probs) and delta<1e-4,delta
 # event_loop_overlap launches the next pass before resolving the previous finish.
 # Only the first j entries have scheduler delivery records. Require any remaining
 # carry stream to form exactly one complete independent stop chain.
 tail=probs[j:];hstop=cfg['h'];surv=1.
 if len(tail):
  assert 0<len(tail)<=13 and rr[-1]['after']==96
  for step,q in enumerate(tail,2):
   surv=__import__('numpy').float32(surv*q)
   assert (bool(1-surv>hstop) or step==14)==(step==len(tail)+1)
 print('qual: delivered decisions, speculative suffix observations',j,len(tail))
 return dict(checks=j,suffix_not_emitted=len(tail),suffix_chain_stop=True,max_prob_abs=float(delta),h=cfg['h'],passed=True)
def gate():
 summary={};s=Counter()
 for i in (0,1):
  c=audit(i,'qual'); folder=Path('out')/f'qual{i}';old=oldcases('presp',i)
  assert rd(folder/'eager-graph.json')['pass_all'] and rd(folder/'switches.json')['passed']
  assert rd(folder/'numeric.json')['n']>0
  for (k,m),(x,r) in c.items():
   if (k,m) in old:
    assert pattern(old[k,m][1])==pattern(r) and old[k,m][0]['ids']==x['ids'],(i,m)
   if m=='specpp':summary[str(i)]=cpu_spec(folder,r)
   for y in r:
    assert 'argmax' in y
    s['rounds']+=1;s['flush']+=y['ring_before'][2]
    s['wrap']+=int(y['ring_before'][1]>y['ring_after'][1])
    s['first' if not y['accepted'] else 'full' if y['accepted']==y['k'] else 'partial']+=1
    s[m]+=len(y['decisions'])
 assert all(s[k]>0 for k in ('first','wrap','partial','flush','full','linear11','svip-tuned','svip-h16','svip-h24','linearM211','dv','specpp','v3')),s
 subprocess.run([sys.executable,'-B','ring512.py'],check=True)
 dump('gate512.json',dict(counts=dict(s),spec=summary,passed=True,original_checked_per_gpu=10))
 print('gates passed',s,summary,flush=True)
def card(i,tags):
 f=open(f'ops/launch{i}.lock','w');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
 for tag in tags:
  if tag!='qual':assert rd('gate512.json')['passed']
  pairs=names(i,tag)
  assert all(Q[x]['gpu']==i for x,m in pairs)
  for attempt in range(3):
   try:
    go(tag,i,'p1check'if tag=='qual'else 'm1formal',96 if tag=='qual'else 4096,pairs,'frozen.json')
    break
   except RuntimeError:
    name=tag+str(i)
    logs=sorted(Path('ops').glob(name+'.*.log'))
    err=logs[-1].read_text(errors='replace')[-10000:]
    if list(Path('out',name).glob('*.divergence.json')) or 'AssertionError' in err or attempt==2:raise
    if not any(msg in err for msg in ('Address already in use','Timed out','Connection reset','NCCL error','Broken pipe','CUDA out of memory')):raise
    time.sleep(40*(1+attempt))
  audit(i,tag);print('validated',i,tag,flush=True)
def run():
 f=open('ops/driver.lock','w');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
 for tags in [['qual'],['pre','formal','post']]:
  procs=[subprocess.Popen([sys.executable,'-Bu','audit512.py',str(i),*tags],stdout=open(f'ops/card{i}.txt','a'),stderr=subprocess.STDOUT)for i in [0,1]]
  st=[p.wait()for p in procs];assert st==[0,0],st
  if tags==['qual']:gate()
 dump('COMPLETE.json',dict(formal=512,controls=24,finished=time.time(),old=224,unique=736))
 print('PASS 512+24')
if __name__=='__main__':
 if len(sys.argv)>1:card(int(sys.argv[1]),sys.argv[2:])
 else:run()
