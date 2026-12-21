"""Private reevaluation and de-identification. No reference text, sequence, confidence or GPU ID is exported."""
from lib4 import *
from reference import *
from kda_r8_one_read import OLD as PRIOR,SHA,public
import math,gzip,io,platform
P=D/'public';O=D.parent/PRIOR;Z=D/'bundle'
mm=md()
def files(stage):
 expect=[r for r in rows(D/'jobs.csv') if r['stage']==stage]
 root=D/stage
 assert read(root/'closed.json')['rc']==0 and len(paths(stage))==len(expect)
 cache={};seen=set()
 for row in expect:
  name=row['key'] if row['rep']=='0' else '-'.join([row['key'],row['method'],row['rep']])
  assert name not in seen and sealed(stage,name);seen.add(name)
  u=read(root/'receipts'/(name+'.json'))
  key=u['key']
  assert (key,u['method'],u['rep'],u['seq'])==(row['key'],row['method'],int(row['rep']),int(row['seq']))
  op=root/'ops'/u['op']
  if op not in cache:
   control=read(op/'gate43.json')
   assert control['pinned'] and control['graphs']==28 and control['backends']==15 and control['units']==1785
   assert u['package']==control['package']==(None if stage in ('cal','price') else sha(Z/'models.json'))
   assert read(op.with_suffix('.json'))['rc']==0
   assert all(sha(root/'src'/n)==h for n,h in read(root/'sources.json').items())
   cache[op]=verify_engine(op,row['card'],True)
  d=read(D/u['doc']);g=cache[op]
  assert d['trace']==read(op/('trace-'+d['rid']+'.json'))
  match(d,key);trace(d,g)
  assert d['start_ns']+d['ttft_ns']==d['first_ns']==d['end_ns']-d['decode_ns']
  for r in d['trace']['rounds']:
   assert r['logical']==r['L']+1 and r['target_launch']==r['k']+1 and r['extend']==1
  yield row,u,d,g
def unpack(arm,k,p):
 if arm not in METHODS[2:]:
  assert not p
  return (0,0,0,0,0,0)
 if arm=='Q23':
  assert p==[[2,k,'LOCK',k]] and k in (2,3)
  return (2,1,0,0,1,int(k==3))
 m=1;b1=0;b2=0
 assert p
 for i,a in enumerate(p):
  assert a[0]==m and m<=a[1]<=15
  if arm=='C3':
   assert a[2]==(-1 if a[1]>m+1 else m+1)
   op,b=('CHECK',1) if a[2]<0 else ('LOCK',a[2])
  else:
   op,b=a[2:]
  if op=='LOCK':
   assert i==len(p)-1 and k==b and (arm=='C3' or a[1]==b)
   return m,len(p),b1,b2,int(i==0),int(m<k)
  assert op=='CHECK' and i<len(p)-1 and m+b<15
  assert arm=='C3' or b in STEPS[arm]
  b1+=int(b==1);b2+=int(b==2);m+=b
 raise ValueError(arm)
def gather_requests():
 requests=[];digests={};pairs=defaultdict(set);tracehash={}
 raw=P/'rounds.csv.gz'
 with gzip.GzipFile(str(raw)+'.tmp','wb',compresslevel=3,mtime=0) as out:
  def write(line):out.write((line+'\n').encode())
  write('seq,turn,before,k,L,logical,N,readbacks,actions')
  for card in 'AB':
   for job,u,d,g in files('natural'+card):
    key=job['key'];m=job['method'];seq=u['seq'];x=mm[key];b=band(x)
    v=d['trace']['rounds'];f=v[0];totals=Counter()
    assert f['controller']==(None if m=='Native3' else 'C' if m=='C3' else 'Q') and f['group']==m and f['package']==sha(Z/'models.json')
    if m in METHODS[2:]:assert f['bound']==[key,'C3',x['fold'],b]
    h=hashlib.sha256()
    for j,r in enumerate(v):
     k=r['k'];path=r.get('actions',[])
     if m in METHODS[:2]:assert k==3
     if m!='Native3':assert r.get('staged',1)==k
     assert r['draft']==1
     l,n=r['L'],r['N']
     end,rd,c1,c2,single,ahead=unpack(m,k,path)
     totals.update([f'k{k}']);totals.update(dict(sum_m=end,reads=rd,b1=c1,b2=c2,single=single,ahead=ahead,L=l,proposed=k,crop=1+l-n))
     line=','.join(map(str,(j,r['before'],k,l,l+1,n,rd,'|'.join(':'.join(map(str,w)) for w in path))))
     h.update((line+'\n').encode());write(str(seq)+','+line)
    tracehash.setdefault((key,m),set()).add(h.hexdigest())
    digests.setdefault(key,set()).add(d['output_sha'])
    pairs[card,key,u['rep']].add(m)
    requests.append(dict(seq=seq,card=card,key=key,method=m,rep=u['rep'],band=b,entropy=x['entropy'],fold=x['fold'],
       **{name:d[name] for name in ('input_sha','input_len','output_sha','n','decode_n','ttft_ns','decode_ns','total_ns')},
       stop=d['finish']['type'],a1_match=1,peak=d['trace']['peak'],reserved=d['trace']['reserved'],rounds=len(v),path_sha=h.hexdigest(),
       **{k:totals[k] for k in ['L','proposed','sum_m','reads','b1','b2','single','ahead','crop',*[f'k{j}' for j in range(1,16)]]}))
 Path(str(raw)+'.tmp').replace(raw)
 assert len(pairs)==192 and all(len(v)==9 for v in pairs.values()) and len(digests)==32 and all(len(v)==1 for v in digests.values())
 table(P/'requests.csv',requests)
 return sum(r['rounds'] for r in requests),sum(len(v)>1 for v in tracehash.values())

def gather_cost(phase):
 clocks=[];details=[];fees=[];seen=set()
 models=read(Z/'models.json') if phase!='price' else None
 base=read(D/'frozen/models.json')['C3']
 hist=labels();q23=public(O/'public')
 for j,u,d,g in files(phase):
  key=j['key'];b=band(mm[key]);f=mm[key]['fold'];pr=read(O/f'collectA/receipts/{key}.json')
  anchor_count=0
  for path in u['files']:
   if not path.endswith('.cost'):continue
   z=read(D/path);pos=z['anchor'];ix=key,pos
   assert z['key']==key and ix not in seen;seen.add(ix)
   anchor_count+=1;tag=dict(key=key,anchor=pos,band=b,fold=f)
   prior=O/'collectA/ops'/pr['op']/f'{key}-{pos}'
   raw=read(str(prior)+'.inc');chain=read(str(prior)+'-15.seal')['ids']
   assert z['prefix_sha']==hist[ix]['prefix_sha'] and z['restored'] and z['seed']==raw['seed'] and ids(chain)==hist[ix]['candidate_sha']
   old={};measure=set()
   for method,v in z['variants'].items():
    k=v['k'];n=v['n'];trace0=v['actions'];a=trace0
    assert v['chain']==ids(chain[:k]) and v['L']==min(raw['L'],k)==n-1
    assert v['target'][:n]==d['ids'][pos:pos+n] and v['raw_hash']==ids(v['target'][:n]) and v['width']==k+1
    audit=sig({s:v[s] for s in 'state conv score_sha target_kv draft_kv next_seed valid_ring'.split()})
    assert old.setdefault(k,audit)==audit and v['ref']['rel_l2']<1e-4
    if phase=='price':assert int(method)==k
    if method in METHODS[2:]:
     assert v['bound']==[key,'C3',f,b] and v['negative'] and v['p_err']<1e-5
     x=v['seen']
     assert len(x)==a[-1][0] and max(abs(i-j) for i,j in zip(x,raw['prob']))<1e-5
     if method=='Q23':assert k==q23[key,str(pos)]['k']
     if method in ARMS:
      for xp in [x,x+list(reversed(raw['prob'][len(x):])),raw['prob']]:
       assert route(xp,base[f],models[f],b,method)==(k,a)
     if method=='C3':
      from math4 import actions
      assert actions(x,base[f],b)==(k,a)
     assert z['variants']['pre_'+method]['k']==k
    end,reads1,b1,b2,single,ahead=unpack(method,k,trace0)
    details.append(dict(**tag,method=method,k=k,L=v['L'],n=n,first_reject=n if n<=k else '',m=end,reads=reads1,b1=b1,b2=b2,single=single,ahead=ahead,
     actions=json.dumps(a,separators=(',',':')),audit_sha=audit,rel_l2=v['ref']['rel_l2'],prefix_sha=z['prefix_sha'],
     **dict(zip(('proposal_ms','target_ms','post_ms'),v.get('events',['','',''])))))
   for w in z['wall']:
    step=w['step'];k=w['k'];ref=z['variants'][step];cell=step,w['rep']
    assert cell not in measure and w['rep'] in (1,2,3) and w['graph']==g[str(k)] and type(w['wall_ns'])==int and w['wall_ns']>0
    assert all(w[t]==ref[t] for t in ('actions','n','k','raw_hash','L','width'))
    measure.add(cell)
    clocks.append(dict(**tag,method=step,k=k,n=w['n'],rep=w['rep'],ns=w['wall_ns']))
   assert len(measure)==(45 if phase=='price' else 48)
   for v in z['fees']:fees.append(dict(**tag,**v,delta=v['on']-v['off']))
  assert anchor_count==sum(ix[0]==key for ix in hist)
 assert len(fees)==len(paths(phase))*78
 if phase=='gateB':return len(seen)
 assert seen==set(hist)
 name='price' if phase=='price' else 'snapshot'
 table(P/(name+'_actions.csv'),details);table(P/(name+'_ns.csv'),clocks)
 table(P/(name+'_fee_ns.csv'),fees)
 return len(clocks)
def checks_cal():
 hist=set(labels());seen=set();x=[]
 for job,u,d,g in files('cal'):
  k=job['key'];rr=[]
  assert k not in seen;seen.add(k)
  for v in d['trace']['rounds']:
   a=v['before'];n=v['N']
   assert v['k']==15 and v['candidate'][0]==d['ids'][a-1] and v['pred'][:n]==d['ids'][a:a+n]
   assert v['L']==next((i for i in range(15) if v['candidate'][1+i]!=v['pred'][i]),15)
   if d['n']-a>16 and (k,a) not in hist:rr.append(v)
  for v in sorted(rr,key=lambda v:hashlib.sha256(('446:%s:%s'%(k,v['before'])).encode()).digest())[:64]:
   x.append(dict(key=k,anchor=v['before'],prob=v['prob'],L=v['L'],fold=int(mm[k]['fold']),band=band(mm[k])))
 assert len(seen)==32 and sorted(x,key=strkey)==sorted(read(Z/'calibration.json'),key=strkey)
 return len(x)
def strkey(r):return r['key'],r['anchor']

def telemetry():
 root=read('manifest.json');cards=root['cards'];trials=[];uids=[]
 assert cards['A']!=cards['B'] and root['protocol']==sha('protocol.json') and root['jobs']==sha('jobs.csv')
 for s in ['price','cal','panel','gateB','naturalA','naturalB']:
  for i,p in enumerate(sorted((D/s/'ops').glob('trial_*.json'))):
   x=read(p);op=p.with_suffix('');e=op/'exit.rc'
   trials.append(dict(stage=s,card=x['role'],attempt=i+1,start=x['start'],end=x.get('end'),rc=x.get('rc','interrupted'),sources=x['source'],exit_code=int(e.read_text()) if e.exists() else 'missing'))
   if x.get('rc')==0:
    assert e.exists() and int(e.read_text())==0
    m=read(op/'manifest.json');uids.append((m['pid'],x['role'],m['start'],x['end'],s))
    assert m['visible']==cards[x['role']] and x['protocol']==root['protocol']
    put(P/('engine_'+s+'.json'),{k:m[k] for k in ('route','splits','numeric','torch','sglang','triton','cuda','python','gpu','mode','block')})
 if (D/'ops/revision.json').exists():
  rev=read('ops/revision.json')
  assert rev['current']==sha('device43.py') and rev['prior']==sha('rev1/device43.py')
  for s in rev['invalidated']:
   for i,p in enumerate(sorted((D/'rev1'/s/'ops').glob('trial_*.json'))):
    x=read(p);op=p.with_suffix('');e=op/'exit.rc'
    trials.append(dict(stage='excluded_'+s,card=x['role'],attempt=i+1,start=x['start'],end=x['end'],rc=x['rc'],sources=x['source'],exit_code=int(e.read_text())))
  def line(f,k):return next(v for v in Path('logs/'+f+'.log').read_text().splitlines() if v.startswith(k))
  obs=line('sum','mean of 1..15').split()[-2:]
  assert list(map(float,obs))==[8.,120.] and line('sum','disagree')=='disagree {}'
  assert '100' in line('head_sg','disagree')
  put(P/'recovery.json',dict(change=rev,control_average=list(map(float,obs)),probe='R8 probabilities, first divergent action D0 at anchor 6. Historical SGLang classifier reevaluation, 246 prefixes by four D2 arms. Standalone CUDA graph. No target cost used.',failed=line('head_sg','disagree'),native_torch=line('head','disagree'),corrected=line('sum','disagree'),gain_error_before=float(line('head_sg','errors').split()[2]),gain_error_after=float(line('sum','errors').split()[2])))
 table(P/'trials.csv',trials)
 binding=Counter()
 with open('logs/bindings.jsonl') as f:
  for line in f:
   for x in json.loads(line):
    role=x['env']['P4_ROLE'];s=x['env']['P4_STAGE']
    assert cards[role]==x['uuid']==x['env']['CUDA_VISIBLE_DEVICES']
    assert Path(x['wd']).samefile(D/s)
    for pid,r,lo,hi,stage in uids:
     if pid in x['parents'] and lo<=x['time']<=hi:
      assert s==stage and role==r
      binding[stage]+=1
 assert len(binding)==6,binding
 side=[];together=0.;previous=None;last={}
 with open('logs/monitor.jsonl') as f:
  for line in f:
   z=json.loads(line);active={}
   for v in z['gpus'].splitlines():
    uuid,t,freq,util,mem,power=map(str.strip,v.split(','))
    r=next(a for a,b in cards.items() if b==uuid)
    tt=float(z['time'])
    stage=next((s for pid,card,lo,hi,s in uids if r==card and lo<=tt<=hi),'')
    pids=[v for v in z['pids'].splitlines() if uuid in v]
    assert len(pids)<=1 or not stage,('external load',stage,tt)
    if pids and stage:active[r]=stage
    side.append(dict(t=tt-root['start'],role=r,stage=stage,procs=len(pids),temp=t,clock=freq,util=util,MiB=mem,power=power))
   if previous and len(active)==len(last)==2 and 0<tt-previous<=30:together+=tt-previous
   previous=tt;last=active
 assert together>0
 table(P/'telemetry.csv',side)
 put(P/'overlap.json',dict(simultaneous_context_seconds=together,bindings=binding,attempts=len(trials),retry=[r for r in trials if r['rc']!=0]))
 return together
def verify():
 from analysis43 import diagnostics
 from recompute import recompute
 from independent import audit
 assert (D/'ops/gpu_done.json').exists()
 t=telemetry()
 n=checks_cal()
 price=gather_cost('price');spot=gather_cost('gateB');wall=gather_cost('panel')
 assert price==11070 and wall==11808
 total,drift=gather_requests()
 diagnostics()
 sp.run([sys.executable,"-B","explain43.py"],check=True)
 for name in ['protocol.json','jobs.csv']:shutil.copyfile(D/name,P/name)
 recompute(P)
 res=audit(P)
 summary=dict(cards=2,prompts=32,external=128,train=5756,calibration=n,price_branches=3690,price_ns=price,snapshot_ns=wall,gateB=spot,requests=len(rows(P/'requests.csv')),rounds=total,trajectory_variants=drift,overlap_s=t,checks=res,package=sha(Z/'models.json'))
 put(P/'verification.json',summary)
 table(P/'T1.csv',[{k:v for k,v in summary.items() if k!='checks'}])
 print('Verified',summary,flush=True)
if __name__=='__main__':
 if sys.argv[1]=='verify':verify()
 elif sys.argv[1]=='report':
  import report43
  report43.run(P)
 else:raise ValueError()

