"""Regenerate all derived measurements in a clean directory. Compare their bytes."""
import tempfile,subprocess,sys,hashlib,shutil,os,csv,json
from pathlib import Path
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main(dst):
 base=Path(__file__).resolve().parent;res=dst.resolve()
 def rows(p):return list(csv.DictReader((res/p).open()))
 stats={}
 for name in ['inputs','natural','online','strict_branches','profiles','features','labels','anchor_map','T3','T5']:
  stats[name]=len(rows(name+'.csv'))
 assert stats['natural']==stats['online']==1152
 assert stats['inputs']==32 and stats['T3']==90
 assert stats['strict_branches']%45==stats['profiles']%45==0
 assert stats['features']==stats['labels']==15*stats['anchor_map']
 assert len({r['signature'] for r in rows('natural.csv')})==1
 with tempfile.TemporaryDirectory() as td:
  f=Path(td)
  for p in res.glob('*'):
   if p.name in ['natural.csv','strict_branches.csv','all_branches.csv','profiles.csv','features.csv','labels.csv','inputs.csv','T1_summary.csv','T7_attempts.csv','anchor_map.csv','rebuild.csv','backend.json','T2_backend.csv','T1_snapshots.csv','seed_check.csv']:shutil.copy2(p,f/p.name)
  checks=set(p.name for p in f.iterdir())
  subprocess.run(['bash',str(base/'recalc.sh'),str(f)],env=dict(os.environ,PYTHON=sys.executable),check=True)
  derived=sorted(p.name for p in f.iterdir() if p.name not in checks)
  differences=[n for n in derived if not (res/n).exists() or digest(f/n)!=digest(res/n)]
  summary=dict(rows=stats,derived=derived,differences=differences)
  (res/'regeneration.json').write_text(json.dumps(summary,indent=2)+'\n')
  if differences:raise RuntimeError(differences)
 print('REPRODUCED',stats)
if __name__=='__main__':main(Path(sys.argv[1]))
