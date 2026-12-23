"""Independent private validation. No input or output tokens are exported."""
import csv,hashlib,json,os,sys,subprocess,collections,array
from pathlib import Path
BASE=Path(__file__).resolve().parents[1]
PH=os.environ.get('P12_PHASE','P1')
R=BASE/'deploy'/PH
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def ih(a):return hashlib.sha256(array.array('I',a)).hexdigest()
def wr(p,d):
 tmp=p.with_suffix('.pending'); tmp.write_text(json.dumps(d,indent=2)); tmp.replace(p)
def session(model,i,phase,complete=True):
 w=R/model;tag=phase+str(i);out=w/'out'/tag
 plan=read(w/'plans'/(tag+'.json'))[tag]; h=(w/'plans'/(tag+'.sha')).read_text()
 m=read(out/'manifest.json')
 assert m['protocol']==h and m['schedule']==tag and m['code_sha256']==sha(w/'src/online3.py')
 assert m['p0']==dict(fix='aligned2',stage='p1check' if phase=='qual' else 'm1formal',device=i)
 assert m['gpu']=='NVIDIA GeForce RTX 4090' and m['sglang']=='0.5.19' and m['ring']==32
 assert m['model'].split('@')[0]=='Qwen/Qwen3.5-'+model and m['seed']==1 and m['natural_stop'] and m['kmax']==15
 assert m['gpu_uuid']==subprocess.check_output(['nvidia-smi','-i',str(i),'--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
 assert read(out/'controller.json')==read(w/'frozen.json') and m['executions']==plan['jobs']
 assert m['cap']==(4096 if phase=='formal' else (64 if model=='9B' else 96))
 if complete:assert read(out/'complete.json')==dict(passed=True,suite='online',requests=len(m['executions']))
 assert len(read(out/'mtp_check.json'))==15
 c=read(out/'captures.json')
 assert c['target']==32 and c['widths']==list(range(2,17))
 graph=read(out/'graphs.json');path=read(out/'target-path.json')
 assert graph['target_split_count']==graph['draft_extend_split_count']==path['split_count']==32
 assert graph['ring']==32 and graph['real_and_graph_batch']==1 and not graph['adaptive_controller']
 assert graph['target_widths']==graph['draft_extend_widths']==c['widths']==c['extend']
 assert path['route']=='grouped' and path['partial_dtype']=='torch.float32'
 assert {(x['layer'],x['query_rows']) for x in path['dispatch_shapes'] if x['kv_dtype']==x['query_dtype']=='torch.bfloat16' and x['batch']==1}=={(i,j)for i in range(3,32,4)for j in range(2,17)}
 assert read(out/'action-parity.json')['passed']
 v=read(out/'physical.json')
 assert v['buffers']['temporal']['dtype']=='torch.float32' and v['ring_length']==32 and v['state_kv_dtype']=='torch.bfloat16'
 assert read(out/'draft_kv.json')['dtype']=='torch.bfloat16'
 old=read(BASE/'manifest.private.json')
 assert read(out/'mtp_check.json')==old['models'][model]['mtp'][i]
 assert old['devices'][i]==m['gpu_uuid']
 assert set(m['methods'])==set(plan['methods'])
 args=m['argv']
 for flag,val in [('--context-length','40750'),('--speculative-num-steps','15'),('--speculative-num-draft-tokens','16'),('--linear-replayssm-cache-len','32')]:
  assert str(args[args.index(flag)+1])==val
 assert '--disable-cuda-graph' not in args
 if phase=='formal':
  oq=w/'out'/('qual'+str(i))
  cq=read(oq/'captures.json');q=read(oq/'p12_checks.json')
  assert cq['count']-c['count']==61+q['added_graphs']
  assert all(c[k]==cq[k] for k in c if k!='count')
 return plan,out,h,m
def validate(w,out,k,method,job_id,h,i,phase,rep):
 ref=read(w/'ref'/str(i)/(k+'.json'))
 name='early:'+ref['group']+':'+k+':'+method+':'+str(rep)+'.json'
 f=out/'requests'/name;rf=out/'rounds'/name
 x=read(f); rs=read(rf)
 assert x['protocol']==h and x['job_id']==job_id and x['run_id']==BASE.name and x['phase']==PH and x['protocol_sha']==(BASE/'ops/protocol').read_text().strip() and x['repeat']==rep and x['key']==k and x['method']==method
 assert x['input_sha256']==ref['input_sha256'] and x['input_tokens']==ref['input_tokens']
 assert x['ids']==ref['ids'][:x['limit']] and x['output_sha256']==ih(x['ids']) and x['output_tokens']==len(x['ids'])
 if phase=='formal': assert x['finish']==ref['finish'] and x['limit']==4096 and x['output_sha256']==ref['output_sha256']
 assert x['finish']['type'] in ['stop','length'] and (x['finish']['type']!='length' or x['output_tokens']==x['limit'])
 assert not set(x['ids'][:-1])&{248044,248046}
 assert x['first_tokens']==1 and x['decode_tokens']==x['output_tokens']-1
 pts=x['packets']; assert pts[0]==[1,x['first_packet']] and pts[-1][0]==len(x['ids'])
 assert all(y[0]>z[0] and y[1]>=z[1] for z,y in zip(pts,pts[1:]))
 assert x['end']>=pts[-1][1] and x['first_packet']>x['start'] and x['seconds']==x['end']-x['start'] and x['decode_seconds']==x['end']-pts[0][1] and x['ttft']==pts[0][1]-x['start']
 assert sha(rf)==x['rounds_sha256'] and x['verify_count']==x['rounds']+x['non_emitting_rounds'] and x['rounds']==len(rs)
 pos=1
 for y in rs:
  d=y['k'];n=y['after']-y['before'];a=y['actions'];ms=y['decisions']
  assert y['method']==method and y['graph'] and y['verify_width']==d+1 and 1<=d<=15 and y['before']==pos
  assert 1<=n<=y['accepted']+1<=d+1 and (n==y['accepted']+1 or y['after']==len(x['ids']))
  assert y['draft_graph_steps']==d-1 and sum(y['bursts'])==d-1
  if method.startswith('fixed'):assert d==int(method[5:]) and not a and not ms
  else:
   assert a[-1]==d and len(a)==len(ms) and all(ms[j+1]==ms[j]-v and v<0 for j,v in enumerate(a[:-1]))
   assert type(y['p12_extend'])==bool
   if y['p12_extend']:assert method.endswith('11') and d==ms[-1]+1
   if method=='linearStatic11':assert d==5 and not y['p12_extend']
   if method!='v3':
    assert ms==list(range(1,len(a)+1)) and d in [ms[-1],ms[-1]+1]
    if method.endswith('11'):assert d==ms[-1]+1
    if method=='linno':assert d==ms[-1] or d==15
  assert y['wall_ns']>0 and y['sync_ns']>=0
  pos+=n
 assert pos==len(x['ids'])
 return x,rs
def gate():
 from collections import Counter
 sys.path.insert(0,str(BASE/'GDN_P1_P2_4090'))
 from policy_reference import step
 summary=[];rows=[];evidence=[]
 for model in ('9B','4B'):
  w=R/model;mp={v:k for k,v in read(w/'methods.json').items()}
  for i in [0,1]:
   plan,out,h,m=session(model,i,'qual'); c=Counter()
   q=read(out/'p12_checks.json')
   assert q['comparisons']==2*len(mp)*15*69 and read(out/'eager-graph.json')['pass_all']
   assert read(out/'switches.json')['exhaustive']==480
   assert read(out/'numeric.json')['tie']==[0,1,0]
   assert len(q['rows'])==len(mp)*2
   for key,method,rep in plan['jobs']:
    j=plan['meta'][key+':'+method+':'+str(rep)]
    x,rs=validate(w,out,key,method,j['job_id'],h,i,'qual',rep)
    assert x['assignment']==j and len(rs)
    first=BASE.with_name(BASE.name.removesuffix('_r2'))/'deploy'/PH/model/'out'/('qual'+str(i))
    if PH=='P1' and first!=out and (first/'complete.json').exists():
     prev=read(first/'rounds'/(x['rid']+'.json'))
     assert len(prev)==len(rs) and all(all(old[t]==new[t] for t in ('k','accepted','before','after','actions','argmax','ring_after','candidates')) for old,new in zip(prev,rs,strict=True))
     c['encoding_matched']+=len(rs)
    a,b,c0=0,0,0
    for r in rs:
     d=r['k'];n=r['after']-r['before'];u=x['input_tokens']+r['before']-1
     assert r['verify_positions']==list(range(u,u+d+1)) and r['candidates'][0]==x['ids'][r['before']-1]
     l=next((j for j,(s,t)in enumerate(zip(r['candidates'][1:],r['argmax'])) if s!=t),d)
     assert len(r['raw_emitted'])==l+1 and r['raw_emitted']==r['argmax'][:l+1] and r['raw_emitted'][:n]==x['ids'][r['before']:r['after']]
     c0=int(c0 or a>16); assert r['ring_before']==[a,b,c0]
     na=l+1 if c0 else a+l+1;nb=(a+b)%32 if c0 else b;nc=int(na+2*(d+1)>32)
     assert r['ring_after']==[na,nb,nc] and (na+nb)%32==(r['before']+l)%32
     c['wrap']+=int(nb<b); c['flush']+=c0;c['rounds']+=1;c['first' if l==0 else 'full' if l==d else 'partial']+=1
     c['k1']+=int(d==1);c['k15']+=int(d==15);c['actions']+=len(r.get('checked_actions',[]))
     gpu_diag={k+'_us':sum((z['end_ms']-z['start_ms'])*1000 for z in r['timeline'] if z['stage']==k) for k in ('predict','feature')}
     rows.append(dict(model=model,gpu=i,key=key,method=mp.get(method,method),n_reads=len(r['decisions']),**gpu_diag,pos=r['before'],k=d,width=d+1,accepted=l,delivered=n,flush=c0,wp=a,base=b,wp_after=na,base_after=nb,graph=1,passed=1))
     for ck in r.get('switch_checks',[]):
      arm=mp[method]
      m0,s0=ck['m'],ck['kstar']
      z=m0 if s0==m0 and arm in ('NOEXT40','NOLOCK40') else (m0+1 if m0==14 or (s0<=m0+1 and arm!='NOLOCK40') else -1)
      assert z==ck['action']
      evidence.append(dict(model=model,gpu=i,key=key,arm=arm,pos=r['before'],**ck))
     a,b,c0=na,nb,nc
   assert all(c[n]>0 for n in ('wrap','flush','rounds','first','full','partial','k1','k15','actions')),c
   assert all(not rr.get("errors") for rr in [read(out/"eager-graph.json")])
   summary.append(dict(model=model,gpu=i,**c,mapping=q['comparisons'],checks=q['worst'],parity=read(out/'eager-graph.json')['comparisons']))
   print(summary[-1])
 for name,array1 in [('qualification',rows),('switch_checks',evidence)]:
  with open(BASE/'checks'/(PH+'_'+name+'.csv'),'w')as f:
   wrt=csv.DictWriter(f,fieldnames=list(array1[0]));wrt.writeheader();wrt.writerows(array1)
 wr(BASE/'checks'/(PH+'.gate'),summary)
if __name__=='__main__':gate()
