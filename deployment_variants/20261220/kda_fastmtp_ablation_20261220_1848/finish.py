"""Private final collection. Nothing with token arrays, absolute paths or weight contents is returned."""
import os,csv,hashlib,json,statistics,shutil,sys,math,collections
from pathlib import Path
from runner import read,rows,put,ids
from score import table
from adapter import audit
from rank_native import get_models,schedule,reference,FIELDS
from run_blocks import sha
from design import digest
import recompute
def copy(path):
 dst=Path('results')/path.name
 shutil.copyfile(path,dst)
 assert sha(path)==sha(dst)
def verify():
 root=Path('private');tr=root/'train';nb=root/'native';res=Path('results')
 for f in ['manifest.json','progress.csv','grid.csv','all446.csv','three_seeds.csv','to_native.json']:copy(tr/f)
 for f in ['schedule.csv','natural.csv','partial_k234.csv','identity.json']:copy(nb/f)
 for f in ['fixed.csv','crossfit.csv','ranking.csv','decision.json']:copy(root/'score'/f)
 mods,gpu=get_models(tr/'to_native.json')
 full=rows(nb/'natural.csv')
 grid=rows(nb/'schedule.csv')
 ref=reference(Path('fixed/natural.csv'))
 assert len(full)==len(grid)==1440
 assert [{k:str(v) for k,v in r.items()} for r in schedule(ref,mods,gpu,range(1,6))]==grid
 identity=read(nb/'identity.json')
 assert identity['engine']==sha(root/'method.sha') and identity['adapter']==sha(Path('adapter.py'))
 meta=[];stats=[];loader=set();skipped=[]
 for n in range(1,46):
  folder=nb/('block_%02d'%n)
  jobs=rows(folder/'jobs.csv')
  assert jobs==grid[(n-1)*32:n*32]
  rec=read(folder/'receipt.json');stamped=[dict(r,block=int(r['block']),repeat=int(r['repeat']),k=int(r['k'])) for r in jobs]
  assert rec['stamp']==digest([identity,stamped]) and rec['measurements']==sha(folder/'timing.csv')
  op=(folder/'engine').resolve()
  assert op.samefile(Path('ops')/read(folder/'attempt.json')['id'])
  q=jobs[0]['tag'];wt=Path('models')/q/'model-mtp.safetensors'
  arm=audit(op,jobs,wt)
  assert rows(folder/'timing.csv')==[{k:str(v) for k,v in r.items()} for r in arm]
  assert [{k:str(r[k]) for k in FIELDS} for r in arm]==full[(n-1)*32:n*32]
  m=read(op/'manifest.json')
  sources={name:v['sha256'] for name,v in read(op/'loaded.json')['sources'].items() if name.startswith('sglang.')}
  loader.add(digest(sources))
  meta.append(dict(block=n,tag=q,k=jobs[0]['k'],rep=jobs[0]['repeat'],digest=digest(sources),receipt=rec['measurements'],weight=arm[0]['sha'],**{k:m[k] for k in ('sglang','cuda','python','triton','torch','gpu','uuid','numeric','splits')}))
  for r in arm:
   stats.append(dict(block=n,band=ref[r['key']]['band'],**r))
 table('native_audit.csv',meta)
 table('requests.csv',stats)
 quality=read(res/'audit.json')
 assert len(quality['coverage'])==3 and quality['early_n']==279
 for d in quality['coverage'].values():assert d['restores']==246 and d['outputs_A1_equal']==31
 with open(root/'gpu_load.csv') as f:loads=[x for x in csv.reader(f,skipinitialspace=True) if len(x)==9]
 assert len({x[2] for x in loads})==2 and gpu in {x[2] for x in loads}
 summary=[]
 for dev in sorted(set(x[2] for x in loads)):
  group=[x for x in loads if x[2]==dev]
  row=dict(gpu=dev,samples=len(group))
  for i,f in enumerate(('temperature_C','SM_MHz','mem_MHz','busy_pct','VRAM_MiB','power_W'),3):
   z=[float(x[i]) for x in group if x[i].strip().replace('.','',1).isdigit()]
   if z:row[f+'_p50']=statistics.median(z);row[f+'_max']=max(z)
  summary.append(row)
 put(res/'devices.json',summary)
 if not (res/'gpu_load.csv').exists():copy(root/'gpu_load.csv')
 for x in sorted(nb.glob('.partial*')):
  skipped.append(dict(kind='interrupted-block',attempt=x.name))
 for x in sorted(tr.glob('.partial*')):
  skipped.append(dict(kind='interrupted-training',attempt=x.name))
 for p in sorted(Path('ops').glob('*/exit.rc')):
  if int(p.read_text())!=0: skipped.append(dict(kind='engine',attempt=p.parent.name,code=int(p.read_text())))
 info=dict(trains=34,screened=28,panel=738,measurements=len(full),blocks=45,profiles=30,load_signatures=sorted(loader),failed=skipped)
 put(res/'verification.json',info)
 recompute.main(res,Path('fixed/natural.csv'))
 allow='manifest.json progress.csv grid.csv all446.csv three_seeds.csv to_native.json training_all.json training_first.json historical.json smoke.json service.json A_recheck.json storage.json quality.csv audit.json native_scores.csv short_chain.csv quality_gate.json profiles.csv requests.csv schedule.csv natural.csv partial_k234.csv identity.json fixed.csv crossfit.csv ranking.csv decision.json native_audit.csv verification.json devices.json gpu_load.csv'.split()
 assert all((res/n).is_file() for n in allow)
 for name in allow:
  blob=(res/name).read_bytes()
  assert not any(b in blob for b in (b'/root/',b'/Users/',b'/dev/shm/',b'gpuhome.cc',b'password=',b'"ids":',b'"text":')),name
 (res/'CHECKSUMS.sha256').write_text(''.join(sha(res/n)+'  '+n+'\n' for n in allow))
 print('RECOMPUTED',info)
if __name__=='__main__':verify()
