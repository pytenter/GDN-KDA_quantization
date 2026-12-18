"""User-requested transfer is limited to sanitized results. Never transfer a whole private run."""
from pathlib import Path
import sys,json,subprocess,shutil,hashlib
def run(*args):
 subprocess.run([sys.executable,'-B',*args],check=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
dest=Path(sys.argv[1]);assert not dest.exists()
done=[p for prefix in ('short','long','panel')for d in (0,1) if ((p:=Path(prefix+str(d)))/'independent.json').is_file()]
if done:run('tools/paired_cost.py',*done)
run('tools/archive.py',dest)
for d in done:
 shutil.copyfile(d/'paired_cost.json',dest/(d.name+'_cost.json'))
run('tools/evidence.py',dest)
meta={}
for orig in ('ablate0','ablate1','gate'):
 f=Path(orig+'.rc')
 if f.is_file():meta[orig]=dict(sha=sha(Path(orig+'.log')),exit=int(f.read_text()))
for d in sorted(Path('.').iterdir()):
 if not(d/'driver.rc').is_file():continue
 meta[d.name]=dict(rc=int((d/'driver.rc').read_text()),steps={p.name:int(p.read_text())for p in d.glob('*.*.rc') if p.read_text().strip()})
(dest/'execution.json').write_text(json.dumps(meta,indent=1))
(dest/'SHA256SUMS').write_text(''.join(sha(f)+'  '+f.name+'\n'for f in sorted(dest.iterdir())if f.is_file()and f.name!='SHA256SUMS'))
