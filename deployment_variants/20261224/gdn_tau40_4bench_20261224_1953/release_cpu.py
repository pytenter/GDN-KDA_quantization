"""Run inside the private kit only. The export is strictly allowlisted."""
import csv,os,json,sys,shutil,hashlib,re,datetime,gzip
from pathlib import Path
if not __debug__:raise RuntimeError('assertions disabled')
r=Path(os.environ['RUN'])
kit=Path(__file__).resolve().parent
dst=kit/'export';dst.mkdir(exist_ok=True,mode=0o700)
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def receipt(p,x):
 b=json.dumps(x,ensure_ascii=False,sort_keys=True,indent=2).encode()+b'\n'
 if p.exists():assert p.read_bytes()==b,p.name
 else:
  p.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
  tmp=p.with_suffix('.new');tmp.write_bytes(b);tmp.replace(p)
def copy(src,folder,n):
 s=src/n;p=folder/n;assert not s.is_symlink()
 p.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
 if not p.exists():shutil.copyfile(s,p)
 assert sha(s)==sha(p),n
def rows(p):
 with p.open() as f:return list(csv.DictReader(f))
def dates():
 return [t for t in Path(str(r)+'.driver.log').read_text().splitlines() if re.fullmatch(r'[\d:T.+-]+ (?:short|speed|both) [A-Z]+',t)]
def check_previous(d):
 out={}
 for i in '01':
  f='gpu'+i+'.csv'
  def refs(p):
   return {(z['model'],z['unit'],z['turn']):(z['gpu'],z['input_sha256'],int(z['input_tokens'])) for z in rows(p/f) if z['method']=='ar'}
  before=refs(Path(os.environ['P2_DIR']));now=refs(d)
  assert len(now)==384 and set(now)==set(before)
  assert all(now[k][0]==before[k][0] for k in now)
  mod=[(k,z[2],before[k][2]) for k,z in now.items() if z!=before[k]]
  assert not any(k[0][-1]=='1' for k in mod)
  out[i]={'checked':len(now),'same_hash_length_and_gpu':len(now)-len(mod),'mt_t2_changes':mod}
 return out
def one(sc):
 d=r/(r.name+'_'+sc);folder=dst/sc
 c=read(d/'COMPLETED.json');a=read(d/'audit_raw.json')
 assert a['protocol']==sha(d/'protocol.json') and c['audit']==sha(d/'audit_raw.json') and a['physical']==c['requests']
 assert read(d/'recheck.json')['passed'] and read(d/'recheck.json')['requests']==c['requests']
 assert (d/'ops/weights.log').read_text().count('9B PASS')>=1 and '4B PASS' in (d/'ops/weights.log').read_text()
 assert (d/'ops/qual.rc').read_text().strip()=='0'
 assert not list(d.glob('deploy/*/out/*/*.divergence.json'))
 for n in ['jobs.csv','selection.csv','checks/qualification.json','checks/runner.json','queue.json','audit_raw.json','COMPLETED.json','recheck.json','gpu0.csv','gpu1.csv','public/packets.csv.gz','public/rounds.csv.gz','history.json']:
  copy(d,folder,n)
 data=read(d/'protocol.json');config={k:data[k]for k in ['run_id','origin','base','sampler','stats','runtime','path','base_script']}
 config.update(protocol_sha256=sha(d/'protocol.json'),gpu='NVIDIA GeForce RTX 4090',same_cards_as_pinned_r2=True,shards=2,models={})
 assert data['devices']==read(Path(os.environ['PREVIOUS'])/'manifest.private.json')['devices']
 obs={};events=[]
 for i in '01':
  for row in (d/('ops/worker'+i+'.jsonl')).read_text().splitlines():
   z=json.loads(row);events.append({k:z[k]for k in ['t','gpu','tag','model','event','n','resume','rc'] if k in z})
 for m,model in data['models'].items():
  w=d/'deploy'/m
  assert sha(w/'frozen.json')==model['source']==model['config']
  config['models'][m]=dict(revision=model['model'],frozen_sha256=model['source'],template=model['template'],weights_verified=True,weights_digests=[x.split()[0] for x in model['weights']],mtp_manifest_sha256=hashlib.sha256(json.dumps(model['mtp'],sort_keys=True).encode()).hexdigest(),code_sha256=sha(w/'src/online3.py'))
  for i in '01':
   for st in ['qual','run']:
    for mode in ['AR','SD']:
     name=st+mode+i;path=w/'out'/name
     rec=read(path/'complete.json');assert rec['passed']
     man=read(path/'manifest.json');ph=read(path/'physical.json')
     v={k:man[k]for k in ['cap','methods','sglang','torch','cuda','triton','seed','ring','code_sha256','controller','natural_stop']}
     v.update(checkpoint=ph['buffers']['temporal']['dtype'],kv_dtype=ph['state_kv_dtype'],requests=rec['requests'],p0=man['p0']['fix'])
     if mode=='SD':
      g=read(path/'graphs.json');t=read(path/'target-path.json')
      v.update({k:g[k]for k in ['real_and_graph_batch','target_split_count','draft_extend_split_count','target_widths','draft_extend_widths']})
      v.update(route=t['route'],partial_dtype=t['partial_dtype'],action_parity=read(path/'action-parity.json')['passed'],mtp_matches=read(path/'mtp_check.json')==model['mtp'][int(i)])
      if st=='qual':
       v.update(tie=read(path/'numeric.json')['tie'],switches=read(path/'switches.json')['exhaustive'],comparisons=read(path/'p12_checks.json')['comparisons'],eager_graph=read(path/'eager-graph.json')['pass_all'])
     obs[m+'-'+name]=v
 receipt(folder/'config.json',config);receipt(folder/'instrumentation.json',obs)
 receipt(folder/'events.json',sorted(events,key=lambda j:j['t']))
 if sc=='short':receipt(folder/'input_compatibility.json',check_previous(d))
 print('validated',sc,a['counts'],flush=True)
def finish():
 for sc in ['short','speed']:one(sc)
 assert read(r/'DONE.json')['verified'] and read(r/'DONE.json')['report']==sha(r/'tables/REPORT.md')
 copy(r,dst,'DONE.json')
 for n in ['REPORT.md','rates.csv','effects.csv','aggregate.csv','depth.csv','CHECKSUMS.sha256']:copy(r/'tables',dst/'tables',n)
 for n in ['panel.csv','jobs.csv','sources.json']:copy(Path.cwd(),dst,n)
 snaps=[json.loads(x)for x in (kit/'watch.jsonl').read_text().splitlines() if x]
 temps={str(i):[float(l.split(',')[3])for s in snaps for l in s.get('gpus',[]) if int(l.split(',')[0])==i]for i in [0,1]}
 sched=dates();t=datetime.datetime.fromisoformat(sched[-1].split()[0]);start=datetime.datetime.fromtimestamp(min(p.stat().st_ctime for p in [kit/'submission',r/'identity.json'] if p.exists()),tz=datetime.timezone.utc)
 receipt(dst/'timeline.json',dict(start_driver_or_staging_utc=start.isoformat(),seconds_including_setup=(t-start).total_seconds(),phases=sched,temperatures={i:dict(n=len(v),lo=min(v),hi=max(v),mean=sum(v)/len(v))for i,v in temps.items()},minute_samples=len(snaps),min_free_mib=min(x['disk_mib']for x in snaps)))
if __name__=='__main__':
 os.umask(0o077)
 if sys.argv[1]=='both':finish()
 else:one(sys.argv[1])
 bad=re.compile(rb'/(?:root|home|data\d*|tmp|Users|mnt|workspace)/|GPU-[a-zA-Z0-9]{5}|ssh\.|[a-zA-Z\d._-]+@[a-zA-Z\d_.-]+\.|(?:\d{1,3}\.){3}\d{1,3}[: ]|PRIVATE KEY|access_token|password',re.I)
 out=[]
 for p in sorted(dst.rglob('*')):
  if not p.is_file() or p.name=='RELEASE.sha256':continue
  assert not p.is_symlink()
  if p.suffix=='.gz':
   with gzip.open(p,'rb') as fi:
    header=fi.readline();assert header.split(b',')[0]==b'job_id' and b'ids' not in header and b'text' not in header
  else:assert not bad.search(p.read_bytes()),p.name
  out.append(sha(p)+'  '+str(p.relative_to(dst)))
 (dst/'RELEASE.sha256').write_text('\n'.join(out)+'\n')
 print('safe',len(out),'files')
