"""Read-only audits for cross-task timing. Raw model output and hardware identities stay private."""
from pathlib import Path
import sys,csv,hashlib,os,subprocess,json,collections,array,io,gzip,time
R=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(R/'GDN_TAU40_CrossTask'))
from prepare import engine_sd,sd_for,LIMIT,QUEUE,qual_methods,qual_sd,band,MODELS,configure,sha,filehash,csvbytes,dump
def rd(p):return json.loads(p.read_bytes())
def write(p,b):
 p.parent.mkdir(parents=True,exist_ok=True)
 q=p.with_name(p.name+'.part');q.write_bytes(b if isinstance(b,bytes) else dump(b));q.replace(p)
def ih(a):return sha(array.array('I',a).tobytes())
def rows(p):
 with p.open() as f:return list(csv.DictReader(f))
def check_files():
 j=rd(R/'protocol.json')
 assert j['run_id']==R.name and j['base']=='d212a163265c71e4757d1772ff93dac642b896c9'
 assert j['devices']==subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],text=True).splitlines()
 assert filehash(Path((R/'ops/origin').read_text().strip())/'base.sh')==j['base_script']
 for f,h in j['files'].items():assert filehash(R/f)==h,f
 for m in MODELS:
  subprocess.run(['sha256sum','--quiet','-c',f'deploy/{m}/checksums'],cwd=R,check=True)
  origin=Path(os.environ['PREVIOUS'])/'deploy/P2'/m/'frozen.json'
  assert filehash(origin)==j['models'][m]['source'] and rd(R/'deploy'/m/'frozen.json')==configure(m,rd(origin))
 assert not list((R/'deploy').glob('*/out/*/*.divergence.json'))
 return j
def engine(m,i,tag,complete=True):
 w=R/'deploy'/m
 path=w/'out'/tag
 a=rd(path/'manifest.json')
 t=rd(w/'plans'/(tag+'.json'))[tag]; h=(w/'plans'/(tag+'.sha')).read_text().strip()
 pr=rd(R/'protocol.json')
 ar='AR' in tag;qual=tag.startswith('qual')
 assert a['gpu_uuid']==pr['devices'][i] and a['gpu']=='NVIDIA GeForce RTX 4090' and a['sglang']=='0.5.19'
 assert a['model']==pr['models'][m]['model'] and a['ring']==32 and a['natural_stop'] and a['seed']==1 and a['kmax']==15
 assert rd(path/'controller.json')==rd(w/'frozen.json') and a['controller']==filehash(path/'controller.json')
 assert a['p0']==dict(fix='aligned2',stage='ar' if ar else 'p1check' if qual else 'm1formal',device=i)
 assert a['protocol']==h and a['code_sha256']==filehash(w/'src/online3.py') and a['schedule']==tag
 assert a['cap']==(128 if qual else LIMIT) and a['executions']==t['jobs'] and a['methods']==t['methods']==(['ar'] if ar else (qual_methods(m) if qual else engine_sd(m)))
 if complete:assert rd(path/'complete.json')==dict(passed=True,suite='ar' if ar else 'online',requests=len(t['jobs']))
 v=rd(path/'physical.json')
 assert v['buffers']['temporal']['dtype']=='torch.float32' and v['ring_length']==32 and v['state_kv_dtype']=='torch.bfloat16'
 args=a['argv'];assert '--disable-cuda-graph' not in args and '--disable-radix-cache' in args
 assert str(args[args.index('--linear-replayssm-cache-len')+1])=='32'
 if ar:assert '--speculative-algorithm' not in args
 else:
  assert str(args[args.index('--speculative-num-steps')+1])=='15' and str(args[args.index('--speculative-num-draft-tokens')+1])=='16'
  assert args[args.index('--speculative-algorithm')+1]=='NEXTN'
  assert rd(path/'mtp_check.json')==pr['models'][m]['mtp'][i]
  cap=rd(path/'captures.json');g=rd(path/'graphs.json');p=rd(path/'target-path.json')
  assert cap['target']==g['target_split_count']==g['draft_extend_split_count']==p['split_count']==32
  assert g['ring']==32 and g['real_and_graph_batch']==1 and not g['adaptive_controller']
  assert g['target_widths']==g['draft_extend_widths']==cap['widths']==cap['extend']==list(range(2,17))
  assert p['route']=='grouped' and p['partial_dtype']=='torch.float32'
  assert {(x['layer'],x['query_rows']) for x in p['dispatch_shapes'] if x['kv_dtype']==x['query_dtype']=='torch.bfloat16' and x['batch']==1}=={(l,j) for l in range(3,32,4) for j in range(2,17)}
  assert rd(path/'draft_kv.json')['dtype']=='torch.bfloat16' and rd(path/'action-parity.json')['passed']
  assert rd(path/'classifier.json')==dict(**pr['models'][m]['spec'],carry_dim=4096 if m=='9B' else 2560,start=2,graph=True)
  if qual:
   assert rd(path/'eager-graph.json')['pass_all'] and rd(path/'numeric.json')['tie']==[0,1,0]
   assert rd(path/'switches.json')['exhaustive']==480 and rd(path/'p12_checks.json')['comparisons']==2*15*69 and all(r['comparisons']==14*69 for r in rd(path/'p12_checks.json')['rows'])
 return path,t,h
def reqname(key,arm):return f'early:{band(key)}:{key}:{arm}:0.json'
def validate(y,key,arm,model,x,pos,qual,c):
 d=y['k'];a=y['actions'];ms=y['decisions'];l=y['accepted'];n=y['after']-y['before']
 assert y['graph'] and y['verify_width']==d+1 and 1<=d<=15 and y['before']==pos and y['method']==arm
 assert y['group']==band(key) and 1<=n<=l+1<=d+1 and (n==l+1 or y['after']==x['output_tokens'])
 assert sum(y['bursts'])==y['draft_graph_steps']==d-1 and y['sync_ns']>=0 and y['wall_ns']>0
 if arm in ('owo','ucbspec','ucb4'):
  from tracecheck import Replay
  if pos==1:c['policy']=Replay(arm)
  assert 'observed' in y and y['policy_ns']>=0
  assert a==[d] and ms==[0] and y['bursts']==[d-1]
  c['policy'].check(d,l,y['observed'])
 elif arm.startswith('fixed'):
  assert d==int(arm[5:]) and not ms and not a and y['bursts']==[d-1]
 else:
  assert ms and len(a)==len(ms) and a[-1]==d and all(v<0 and ms[j]-v==ms[j+1] for j,v in enumerate(a[:-1]))
  if arm!='v3':
   assert ms==list(range(2 if arm=='specpp' else 1,ms[-1]+1))
   if arm=='linearTau11':assert d==ms[-1]+1 and type(y['p12_extend'])==bool
   else:assert d==ms[-1] or d==15 and ms[-1]==14
  else:assert ms[0]==1 and all(v in [-1,-2] for v in a[:-1]) and d>=ms[-1]
 if arm=='dv':
  if pos==1:c['gamma']=.6;c['smooth']=None
  assert y['gamma']==c['gamma'] and y['smooth']==c['smooth']
  sm=l/d if c['smooth'] is None else .5*c['smooth']+.5*l/d
  c['smooth']=sm;c['gamma']=.9*y['gamma']+.1*(y['gamma']+(.01 if sm<=.9 else -.01))
 if qual:
  if pos==1:c['ring']=[0,0,0]
  r,b,f=c['ring'];f=int(f or r>16);assert y['ring_before']==[r,b,f]
  z=x['input_tokens']+pos-1
  assert y['verify_positions']==list(range(z,z+d+1)) and y['candidates'][0]==x['ids'][pos-1]
  prefix=next((j for j,(s,t) in enumerate(zip(y['candidates'][1:],y['argmax'])) if s!=t),d)
  assert prefix==l and y['raw_emitted']==y['argmax'][:l+1] and y['raw_emitted'][:n]==x['ids'][pos:pos+n]
  r2=l+1 if f else r+l+1;b2=(b+r)%32 if f else b
  c['ring']=[r2,b2,int(r2+2*(d+1)>32)]
  assert y['ring_after']==c['ring'] and (r2+b2)%32==(pos+l)%32
  if arm=='linearTau11':
   assert len(y['switch_checks'])==len(ms) and all(t['action']==a[j] for j,t in enumerate(y['switch_checks']))
  if arm=='specpp':
   pr=1.
   assert len(y['spec_audit'])==len(ms)
   for j,(step,prior,current,prob,p,stop) in enumerate(y['spec_audit']):
    pr*=prob
    assert abs(pr-p)<1e-5 and step==ms[j] and bool(stop)==(1-p>(.5 if model=='9B' else .9))
    assert (a[j]==step if stop else a[j]==(15 if step==14 else -1))
  if arm=='dv':
   assert len(y['dv_audit'])==len(ms)
   for j,v in enumerate(y['dv_audit']):assert a[j]==(ms[j] if v<y['gamma'] else 15 if ms[j]==14 else -1)
 return y['after']
def validate_file(m,i,tag,key,arm,env,tok,extra=None):
 out,t,h=env
 qual=tag.startswith('qual')
 ar=arm=='ar'
 assert ar or arm in (qual_sd(m,band(key)) if qual else sd_for(m,band(key)))
 w=out.parent.parent
 j=t['meta'][key+':'+arm+':0']
 f=out/'requests'/reqname(key,arm)
 x=rd(f); rf=out/'rounds'/f.name
 name=f.name[:-5];rec=x if ar else rd(out.parent/(('qual' if qual else 'run')+'AR'+str(i))/'requests'/reqname(key,'ar'))
 assert x['assignment']==j and x['job_id']==j['job_id'] and x['rid']==name and x['key']==key and x['method']==arm and x['repeat']==0 and x['group']==band(key)
 assert x['protocol']==h and x['run_id']==R.name and x['protocol_sha']==filehash(R/'protocol.json')
 assert x['phase']==('qual' if qual else 'run') and x['limit']==(128 if qual else LIMIT)
 if j.get('turn')=='2':
  b=rd(out/'bound'/(key+'.json'))
  z=rd(out.parent/('runAR'+str(i))/'requests'/reqname(j['unit']+'-t1','ar'))
  assert b['history_sha256']==x['history_sha256']==ih(z['ids'])==z['output_sha256']
  if not ar:assert b==rd(out.parent/('runAR'+str(i))/'bound'/(key+'.json'))
  if extra:assert b==extra[key]
 else:b=tok[key];assert x['history_sha256']==''
 assert x['input_tokens']==len(b['input_ids']) and x['input_sha256']==ih(b['input_ids'])==b['input_sha256']==rec['input_sha256']
 assert x['output_tokens']==len(x['ids']) and x['ids']==rec['ids'] and x['output_sha256']==ih(x['ids'])==rec['output_sha256'] and x['finish']==rec['finish']
 n=len(x['ids']);stop=x['finish']['type']
 assert stop in ('stop','length') and 1<=n<=x['limit'] and (stop!='length' or n==x['limit'])
 assert not set(x['ids'][:-1])&{248044,248046}
 if stop=='stop':assert x['ids'][-1] in (248044,248046)
 assert x['first_tokens']==1 and x['decode_tokens']==n-1
 pts=x['packets'];assert pts[0]==[1,x['first_packet']] and pts[-1][0]==n
 assert all(v[0]>u[0] and v[1]>=u[1] for u,v in zip(pts,pts[1:]))
 assert x['end']>=pts[-1][1] and x['first_packet']>x['start'] and x['seconds']==x['end']-x['start'] and x['decode_seconds']==x['end']-pts[0][1] and x['ttft']==pts[0][1]-x['start']
 hist=x['graph_histogram']
 fields=['input_tokens','input_sha256','history_sha256','output_sha256','output_tokens','first_tokens','decode_tokens','seconds','ttft','decode_seconds']
 data=dict(**j,run_id=R.name,protocol=x['protocol_sha'],raw_sha=filehash(f),fresh=1,ids_equal=1,stop=stop,**{k:x[k] for k in fields})
 rs=[]
 if not ar:
  assert filehash(rf)==x['rounds_sha256']
  rs=rd(rf);pos=1;c={}
  assert x['non_emitting_rounds']>=0 and x['verify_count']==x['rounds']+x['non_emitting_rounds'] and len(rs)==x['rounds']
  for r in rs:
   pos=validate(r,key,arm,m,x,pos,qual,c)
  assert pos==n and sum(r['accepted']for r in rs)==x['accepted'] and sum(r['k']for r in rs)==x['proposed']
  assert sum(len(r['decisions']) for r in rs)==x['decisions']
  assert x['graph_steps']==x['draft_steps']==x['proposed']-len(rs)
  data.update(rounds=len(rs),verify_count=x['verify_count'],non_emitting=x['non_emitting_rounds'],rounds_sha256=x['rounds_sha256'],accepted=x['accepted'],proposed=x['proposed'],decisions=x['decisions'],feedback_reads=sum(r.get('feedback_read',0) for r in rs),one_more=sum(int(r.get('p12_extend',False)) for r in rs),wall_ns=sum(r['wall_ns'] for r in rs),sync_ns=sum(r['sync_ns'] for r in rs),switch_ns=sum(r['switch_ns']for r in rs),depth_hist=' '.join(str(sum(r['k']==v for r in rs)) for v in range(1,16)))
 else:
  assert hist.get('DECODE/1/1',0)>=n-1 and not hist.get('DECODE/1/0',0),hist
  data.update({k:'' for k in ['rounds','verify_count','non_emitting','rounds_sha256','accepted','proposed','decisions','feedback_reads','one_more','wall_ns','sync_ns','switch_ns','depth_hist']})
 return data,rs,pts,x
def qualify():
 pr=check_files()
 result={}
 for m in MODELS:
  tok=rd(R/'deploy'/m/'input-tokens.json')
  for i in [0,1]:
   stat=collections.Counter()
   for stage in ('AR','SD'):
    tag='qual'+stage+str(i)
    env=engine(m,i,tag)
    assert len(list((env[0]/'requests').glob('*.json')))==len(env[1]['jobs'])
    for key,arm,rep in env[1]['jobs']:
     r,rs,pts,x=validate_file(m,i,tag,key,arm,env,tok)
     stat['req']+=1;stat[r['stop']]+=1;stat['min_input']=min(stat.get('min_input',1024),r['input_tokens'])
     for y in rs:
      stat['rounds']+=1
      stat['full' if y['accepted']==y['k'] else 'first' if y['accepted']==0 else 'partial']+=1
      stat['flush']+=y['ring_before'][2]
      stat[arm]+=1
      stat['verify_with_empty_shards']+=int(y['verify_positions'][0]+y['k']+1<992)
      stat['classifier']+=len(y.get('spec_audit',[]))
      stat['price_check']+=len(y.get('switch_checks',[]))
   print(m,i,stat,flush=True)
   assert stat['req']==sum(1+len(qual_sd(m,band(k)))for k in ['qzero','qchain','qmix','q32','qual-speed8-dev','qual-speed32-dev']) and all(stat[k]>0 for k in qual_methods(m)+['flush','length','stop','full','first','partial','classifier','price_check','verify_with_empty_shards'])
   result[m+'-'+str(i)]=dict(stat)
 write(R/'checks/qualification.json',result)
if __name__=='__main__':qualify()
