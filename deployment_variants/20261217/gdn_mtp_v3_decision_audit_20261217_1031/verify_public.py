"""Recompute the audit in a fresh directory with no GPU, network or raw prompt files."""
from pathlib import Path
import csv,hashlib,math,tempfile,gzip,shutil,subprocess,os,json,sys,collections
R=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else Path(__file__).resolve().parent
def sha(p):
 h=hashlib.sha256()
 with p.open('rb')as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads((R/p).read_bytes())
def data(p):
 with (gzip.open(R/p,'rt') if p.endswith('.gz') else (R/p).open()) as f:
  yield from csv.DictReader(f)
def compare(x,y):
 if x==y:return True
 try:return math.isclose(float(x),float(y),rel_tol=1e-10,abs_tol=1e-10)
 except ValueError:return False
def verify(g,folds,meta,complete):
 keys={k for k,v in folds.items()if v['group']==g}
 assert len(keys)==32 and collections.Counter(folds[k]['fold']for k in keys)==dict.fromkeys(range(4),8)
 assert len(set(folds[k]['input_sha256']for k in keys))==32
 record=dict(inputs=len(keys))
 if (R/(g+'_points.csv.gz')).exists():
  picks=read(g+'_chosen.json')
  assert set(picks)==keys and all(set(x)==set(meta['natural'])for x in picks.values())
  cov=list(data(g+'_coverage.csv'));assert len(cov)==32*3*8
  valid={(v['key'],v['source'],v['plan']):v for v in cov if v['reason']=='ok'}
  ct=collections.Counter();anchors={}
  for v in data(g+'_points.csv.gz'):
   m=v['key'],v['source'],v['plan'];ct[m]+=1
   pos=int(v['generated'])
   assert pos==int(valid[m]['generated']) and 0<=pos-int(v['plan'])<=15
   h=tuple(v[f] for f in ('prefix','state','pages','seed'))
   assert anchors.setdefault(m,h)==h and 1<=int(v['N'])<=int(v['width']) and float(v['T'])>0.
  assert ct==dict.fromkeys(valid,70)
  record.update(starts=len(ct),branches=sum(ct.values()))
  curves=collections.defaultdict(list)
  for row in data(g+'_selection.csv'):curves[row['fold'],row['rule']].append(row)
  assert len(curves)==12
  for (fold,rule),lines in curves.items():
   by=lambda row:abs(float(row['gap'])) if rule=='match' else (-float(row['tps']),float(row['k']))
   choice=min(lines,key=by);assert choice['selected']=='True' and sum(r['selected']=='True'for r in lines)==1
   for k in keys:
    if folds[k]['fold']==int(fold):assert picks[k][rule]==choice['arm']
 elif complete:raise ValueError(g+' branches missing')
 if (R/(g+'_requests.csv')).exists():
  req={(r['key'],r['rep'],r['arm']):r for r in data(g+'_requests.csv')}
  assert set(req)=={(k,j,x)for k in keys for j in ['0','1'] for x in picks[k].values()}
  counts=collections.defaultdict(lambda:[0,1,0,0,0,0])
  for row in data(g+'_rounds.csv.gz'):
   m=row['key'],row['rep'],row['arm']
   i,b,t,k,c,a=counts[m];end=int(row['after'])
   assert (i,b)==(int(row['i']),int(row['before'])) and 1<=end-b<=int(row['k'])+1 and int(row['ns'])>0
   counts[m]=[i+1,end,t+int(row['ns']),k+int(row['k']),c+int(row['checks']),a+min(end-b,int(row['accepted']))]
  assert set(counts)==set(req)
  for m,r in req.items():
   i,b,t,k,c,a=counts[m]
   assert r['input_sha']==folds[m[0]]['input_sha256'] and int(r['input_length'])==folds[m[0]]['length']
   assert [i,b,k,c,a]==[int(r[z])for z in ('rounds','length','K','checks','accepted')]
   assert math.isclose(t/1e9,float(r['clock']),abs_tol=1e-8) and b<=4096
   assert (r['stop']=='length')==(r['cap']=='1')
  checks=list(data(g+'_on_off.csv'))
  assert len(checks)==96 and all(x['equal']=='True'for x in checks)
  record.update(physical=len(req),logical=len(keys)*24,rounds=sum(x[0]for x in counts.values()))
 elif complete:raise ValueError(g+' generation missing')
 return record
def main():
 complete='--partial' not in sys.argv
 if (R/'SHA256SUMS').exists() and '--no-manifest' not in sys.argv:
  for line in (R/'SHA256SUMS').read_text().splitlines():
   h,p=line.split(None,1);assert sha(R/p)==h,p
 hashes=read('hashes.json')['files']
 assert sha(R/'folds.json')==hashes['folds.json'] and sha(R/'PROTOCOL.md')==hashes['PROTOCOL.md']
 meta=read('methods.json');folds=read('folds.json')
 assert meta['controller']==hashes['config.json'] and meta['frozen_inputs']==hashes['input-tokens.json']
 details={g:verify(g,folds,meta,complete)for g in ['speed32','speed8']}
 if complete:
  panel={x['key']:x for x in data('panel.csv')}
  assert read('run_manifest.json')['inputs_sha256']==sha(R/'panel.csv')
  assert panel.keys()==folds.keys() and len({x['source_id']for x in panel.values()})==64
  for k,t in folds.items():assert all(str(t[n])==panel[k][n]for n in t)
  assert len(list(data('checks.csv')))==28
  assert sum(r['logical']for r in details.values())==1536
  for g in details:
   assert (R/(g+'_cost_raw.csv')).exists() and len(list(data(g+'_audit.csv')))==14
   audited=list(data(g+'_audit.csv'))
   assert all(x['protocol']==read('hashes.json')['protocol']for x in audited)
   assert sum(int(z['starts'])for z in audited if z['phase']=='cost')*120==sum(1 for _ in data(g+'_cost_raw.csv'))
   twin=[z for z in data(g+'_width.csv') if z['twin']=='1']
   assert len(twin)==8 and all(z['same_logits']=='1' and z['same_state']=='1' for z in twin)
 with tempfile.TemporaryDirectory()as tmp:
  tmp=Path(tmp)
  for p in list(R.glob('speed*'))+list(R.glob('old_*.csv.gz'))+[R/'P0.json',R/'folds.json',R/'methods.json',R/'summarize.py']:
   if p.is_file():shutil.copyfile(p,tmp/p.name)
  env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1',PYTHONHASHSEED='446')
  subprocess.run([sys.executable,'-B',str(tmp/'summarize.py'),str(tmp)],check=True,cwd=tmp,env=env,stdout=subprocess.DEVNULL)
  compared={}
  for f in sorted(tmp.glob('*.csv')):
   if f.name.startswith('speed'):continue
   with f.open() as a,(R/f.name).open() as b:
    n=0
    for l,r in zip(csv.reader(a),csv.reader(b),strict=True):
     n+=1
     assert len(l)==len(r) and all(compare(x,y)for x,y in zip(l,r)),(f.name,n)
    compared[f.name]=n-1
  if complete:
   shutil.copyfile(R/'report.py',tmp/'report.py')
   subprocess.run([sys.executable,'-B','report.py','.'],check=True,cwd=tmp,env=env)
   assert (tmp/'REPORT.md').read_bytes()==(R/'REPORT.md').read_bytes()
  if complete:assert {'prefix_pairs.csv','natural_pairs.csv','budget_pairs.csv','interaction.csv','segment_pairs.csv','actions.csv'}<=set(compared)
 print(json.dumps(dict(status='PASS' if complete else 'PARTIAL',details=details,regenerated=compared),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
