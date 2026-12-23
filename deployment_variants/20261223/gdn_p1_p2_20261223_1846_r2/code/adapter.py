"""Private two-card adapter for the supplied unmodified P1/P2 controller."""
import os,json,sys,subprocess,time,hashlib,csv,argparse,fcntl,datetime,gzip,io,shutil
from pathlib import Path
from collections import Counter,defaultdict
BASE=Path(__file__).resolve().parents[1]
Q=BASE/'GDN_P1_P2_4090'
sys.path.insert(0,str(Q))
import pipeline as p
from replicate import cross
def timed():
 return datetime.datetime.now(datetime.timezone.utc).isoformat()
def event(a,s,**kw):
 with open(BASE/'ops'/('adapter'+str(a.gpu)+'.jsonl'),'a') as f:
  f.write(json.dumps(dict(utc=timed(),phase=a.phase,event=s,**kw))+'\n')
def load(f):return json.loads(f.read_bytes())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def csvfile(path,rows):
 buf=io.StringIO()
 cw=csv.DictWriter(buf,fieldnames=list(rows[0]))
 cw.writeheader();cw.writerows(rows)
 tmp=path.with_suffix('.temp')
 tmp.write_text(buf.getvalue())
 if path.exists() and path.read_bytes()==tmp.read_bytes():tmp.unlink()
 else:tmp.replace(path)
def verify_files(a):
 assert a.out==BASE and a.protocol==sha(BASE/'manifest.private.json')==(BASE/'ops/protocol').read_text().strip()
 assert a.queue==p.FILES[a.phase] and a.repo==BASE/'repo'
 manifest=load(BASE/'manifest.private.json')
 assert manifest['run_id']==a.out.name
 assert all(sha(BASE/key)==f for key,f in manifest['files'].items())
 assert manifest['base_environment']==sha(Path((BASE/'ops/origin').read_text().strip())/'base.sh')
 assert all(sha(BASE/key)==f for key,f in load(BASE/'ops/adapter_files.json').items())
 if a.phase=='P2':
  assert p.decide(load(BASE/'P1/stats.json'))['run_p2'] and load(BASE/'decision.json')['selected']=='TAU40'
 return manifest
def gather(a,i,export=None):
 import audit_engine as v
 rows=[];track={};gate=BASE/'checks'/(a.phase+'.gate')
 assert len(load(gate))==4
 ph2=a.phase=='P2'
 if ph2:oldB={(r['model'],r['key']):r['action_sha'] for r in csv.DictReader(open(BASE/'P1'/f'gpu{i}.csv')) if r['arm']=='B'}
 last=-1
 for model in p.MODELS:
  w=v.R/model
  plan,out,h,m=v.session(model,i,'formal')
  mp=load(w/'methods.json')
  info=load(w/'frozen.json')
  assert m['controller']==sha(out/'controller.json')
  assert len(list((out/'requests').glob('*.json')))==len(plan['jobs'])==64
  for band in ('speed8','speed32'):
   for name,kind in mp.items():
    cfg=info['live'][band][kind]
    assert cfg['p12_tau']==(dict(speed8=0.35338789336984755,speed32=0.3782330900255322)[band] if name=='A' else .4)
  if export:
   proofs=export[-1]
   proofs[model+str(i)]=dict(card=i,model=model,config=sha(w/'frozen.json'),code=m['code_sha256'],methods=mp,env={k:m[k]for k in ('sglang','cuda','torch','triton','gpu','seed','ring','kmax','cap','natural_stop')},graphs=load(out/'graphs.json'),captures=load(out/'captures.json'),mtp=sha(out/'mtp_check.json'),model_path_verified=True,weights=load(BASE/'manifest.private.json')['models'][model]['weights'])
  for key,method,rep in plan['jobs']:
   j=plan['meta'][key+':'+method+':'+str(rep)]
   job=j['job_id']
   x,rs=v.validate(w,out,key,method,job,h,i,'formal',rep)
   assert j==x['assignment'] and mp[j['arm']]==method and int(j['gpu'])==i and x['start']>last
   assert x['input_sha256']==j['input_sha256'] and int(j['input_tokens'])==x['input_tokens']
   assert x['rid']=='early:'+x['group']+':'+key+':'+method+':'+str(rep)
   last=x['end']
   f=out/'requests'/(x['rid']+'.json')
   sig=hashlib.sha256()
   totals=Counter();hist=[0]*15
   if export:
    rr,pp,ex,_=export
    for z,(c,t)in enumerate(x['packets']):pp.writerow([job,z,c,t-x['start']])
   for z,r in enumerate(rs):
    k=r['k'];ds=r['decisions'];ac=r['actions'];n=r['after']-r['before']
    assert r['rid']==x['rid'] and r['key']==key and r['method']==method and 'timeline' not in r
    assert all(d==-1 for d in ac[:-1])
    assert len(ds)>0 and r['verify_width']==k+1
    sig.update(bytes([k,r['accepted'],n,len(ds),int(r['p12_extend'])]+[d+1 for d in ac]))
    hist[k-1]+=1
    totals.update(dict(decisions=len(ds),accepted=r['accepted'],proposed=k,delivered=n,terminal_plus=int(k>ds[-1]),one_more=int(r['p12_extend']),reads=len(ac),wall_ns=r['wall_ns'],wait_ns=r['sync_ns'],switch_ns=r['switch_ns']))
    if export:
     rr.writerow([job,z,r['before'],r['after'],k,r['verify_width'],r['accepted'],r['draft_graph_steps'],' '.join(map(str,ds)),' '.join(map(str,ac)),r['wall_ns'],r['forward_wall_ns'],r['sync_ns'],r['switch_ns'],int(r['graph']),int(r['p12_extend'])])
   assert totals['delivered']==x['decode_tokens'] and all(totals[k]==x[k] for k in ['decisions','proposed','accepted'])
   ident=(model,key,method)
   if ph2 and j['arm']=='FULL40':
    assert oldB[model,key]==sig.hexdigest(),('P2/FULL40 vs P1/B drift',job)
   if ident in track:assert track[ident]==sig.hexdigest(),('repeat-action-drift',job)
   track[ident]=sig.hexdigest()
   row=dict(**j,run_id=BASE.name,phase=a.phase,protocol=a.protocol,raw_sha=sha(f),fresh=1,ids_equal=int(x['ids']==load(w/'ref'/str(i)/(key+'.json'))['ids']),stop=x['finish']['type'],**{k:x[k]for k in ['output_sha256','output_tokens','first_tokens','decode_tokens','seconds','ttft','decode_seconds','rounds','verify_count','non_emitting_rounds','rounds_sha256']},action_sha=sig.hexdigest(),**totals,depth_hist=' '.join(map(str,hist)),last_packet_s=x['packets'][-1][1]-x['start'])
   if export:
    row['seconds']=x['end']-x['start']; row['ttft']=x['packets'][0][1]-x['start'];row['decode_seconds']=x['end']-x['packets'][0][1]
    ex.append(dict(job_id=job,gpu=i,card_sequence=j['card_sequence'],utc_receipt=datetime.datetime.fromtimestamp(f.stat().st_mtime,datetime.timezone.utc).isoformat(),first_packet=row['ttft'],last_packet=row['last_packet_s'],end=row['seconds'],raw_sha=row['raw_sha']))
   rows.append(row)
 assert len(rows)==128 and [int(x['card_sequence'])for x in rows]==list(range(1,129))
 return rows
def run(a):
 i=a.gpu;ph=a.phase;path=BASE/ph
 import audit_engine as v
 with open(BASE/'ops'/f'worker{i}.lock','a')as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  event(a,'enter')
  if not (BASE/'checks'/f'{ph}.gate').exists():
   subprocess.run(['bash','code/qual.sh',ph,str(i)],check=True)
   event(a,'qualified_local')
   (path/f'ready{i}').touch()
   until=time.monotonic()+1350
   while not (path/f'ready{1-i}').exists():
    assert time.monotonic()<until,'other GPU qualification unavailable'
    time.sleep(2)
   with open(BASE/'ops'/f'gate{ph}.lock','a')as gate:
    fcntl.flock(gate,fcntl.LOCK_EX)
    if not (BASE/'checks'/f'{ph}.gate').exists():v.gate()
  for model in p.MODELS:
   w=v.R/model;out=w/'out'/f'formal{i}'
   if (out/'complete.json').is_file():
    v.session(model,i,'formal')
    continue
   for attempt in range(3):
    if any(out.glob('*.divergence.json')):raise RuntimeError('A1 divergence, retain evidence')
    old=len(list((out/'requests').glob('*.json')))
    event(a,'begin_engine',model=model,attempt=attempt,resumed=old,interrupted_block=bool(old%4))
    rc=subprocess.call(['bash','code/engine.sh',ph,model,str(i),'formal'])
    event(a,'engine_exit',model=model,rc=rc,attempt=attempt)
    if rc==0:break
    if attempt==2:raise RuntimeError(('engine exit',model,i,rc))
    time.sleep(35)
   v.session(model,i,'formal')
  rows=gather(a,i)
  assert rows and all(x['ids_equal']==1 for x in rows)
  csvfile(path/f'gpu{i}.csv',rows)
  event(a,'worker_verified',size=len(rows))
def audit(a,jobs,refs):
 ph=a.phase;path=BASE/ph
 rows=p.read_receipts(path,ph,jobs,refs,a.protocol)
 scoped={};execution=[]
 with gzip.open(path/'rounds.csv.gz','wt')as rr,gzip.open(path/'packets.csv.gz','wt')as pp:
  r,pkt=csv.writer(rr),csv.writer(pp)
  r.writerow('job_id round before after k width accepted draft_graph_steps decisions actions wall_ns forward_ns wait_ns switch_ns graph one_more'.split())
  pkt.writerow(['job_id','packet','n','offset'])
  independent=sum([gather(a,i,(r,pkt,execution,scoped))for i in [0,1]],[])
 csvfile(path/'execution.csv',execution)
 p.put(path/'environment.json',scoped)
 assert len(rows)==len(independent)==len(execution)==256
 assert all(all(str(y[k])==s for k,s in x.items()) for x,y in zip(rows,independent,strict=True))
 s=p.analyse(ph,rows)
 comp=cross(independent,ph,s)
 if ph=='P1':
  assert (all(comp[m]['B/A']['decode']['ci95_pct'][0]>-.5 for m in p.MODELS))==p.decide(s)['run_p2']
 p.put(path/'independent.json',comp)
 checks=load(BASE/'checks'/f'{ph}.gate')
 evidence=dict(preflight_ok=len(jobs)==len(rows)==len(set(r['raw_sha']for r in rows))==256 and len(checks)==4,
  a1_ok=all(r['ids_equal']=='1' and r['output_sha256']==refs[r['gpu'],r['model'],r['key']]['output_sha256'] for r in rows),
  policy_ok=all(q['actions']>0 and q['parity']>0 and q['mapping']>0 for q in checks) and all(x['reads']==x['decisions'] and x['rounds']>0 for x in independent),
  graph_ok=len(scoped)==4 and all(q['graphs']['target_split_count']==q['graphs']['draft_extend_split_count']==32 for q in scoped.values()),
  timing_ok=all(x['seconds']>x['ttft']>0 and x['decode_seconds']>0 for x in independent) and len(comp)==2,
  identity_ok=all(all(x[k]==v for k,v in j.items())for x,j in zip(rows,jobs,strict=True)))
 assert all(evidence.values())
 p.put(path/'audit.json',dict(phase=ph,run_id=BASE.name,protocol=a.protocol,sha256={f'gpu{i}.csv':sha(path/f'gpu{i}.csv')for i in range(2)},rounds=sum(x['rounds']for x in independent),**evidence))
if __name__=='__main__':
 ap=argparse.ArgumentParser()
 ap.add_argument('operation',choices=['worker','audit']);ap.add_argument('--phase',required=True)
 ap.add_argument('--protocol');ap.add_argument('--gpu',type=int)
 for name in ('repo','out','queue'):ap.add_argument('--'+name,type=Path)
 a=ap.parse_args();os.chdir(BASE);os.environ['P12_PHASE']=a.phase
 verify_files(a)
 jobs,refs=p.preflight(a.repo)
 if a.operation=='worker':run(a)
 else:audit(a,jobs[a.phase],refs)
