"""Read-only, two-card paired development snapshot. Never writes to the run."""
from pathlib import Path
import sys,collections,gzip,csv,hashlib,zipfile,json,os
root=Path.cwd()
sys.path.insert(0,str(root/'src'))
from logic_d import *
from archive_d import verify_group,csvb
out=Path(sys.argv[1]).resolve()
assert out.is_dir() and not list(out.iterdir()) and root not in out.parents and out!=root
q=out/'P0_D_9B_development'
q.mkdir(mode=0o700)
profile=sig((root/'ops/protocol.json').read_bytes())
assert profile=='c3520f482271407dd6f281f4a2b796ae360fc8f5b663ef7e85ed9c652ff4bfb5'
plan=read(root/'ops/protocol.json')['settings']
panel=read(root/'data/9B.panel.json')['panel']['dev']
assert len(panel)==104
states=[];sealed=[]
for b in (1,2,3,4,8,13):
 ks=range(1,16) if b in (1,3) else plan['candidate_depths']
 for a,k in [('A',0)]+[(tag,k) for k in ks for tag in 'SR']:
  mats=[]
  state=[]
  for i in [0,1]:
   ok=root/'raw'/key('9B',b,i,'dev',a,k,0)/'ok.json'
   failed=root/'ops/unavailable'/f'9B-{b}-{i}-{a}{k}.json'
   if ok.exists():
    meta=read(ok)
    assert meta['protocol']==profile and len(meta['batches'])==len(jobs('dev',b,i,0))
    mats.append((ok,meta));state.append('sealed')
   elif failed.is_file():state.append(read(failed)['kind'])
   else:state.append('pending')
  states.append(dict(B=b,arm=arm(a,k),gpu0=state[0],gpu1=state[1],included=int(len(mats)==2)))
  if len(mats)==2:sealed.append((b,a,k,mats))
assert len(states)==130
assert all(x['gpu0'] not in ('token_mismatch','cuda_error') and x['gpu1'] not in ('token_mismatch','cuda_error') for x in states)
print('frozen cells',len(sealed),flush=True)
rows=[];req=[]
for b,a,k,mats in sealed:
 indices=[]
 for i,(ok,meta) in enumerate(mats):
  for fn,h in meta['batches']:
   f=ok.parent/fn;assert f.parent==ok.parent and sig(f.read_bytes())==h
   r,w=verify_group(root,f,profile,None)
   assert r['stage']=='dev' and r['B']==b and r['arm']==arm(a,k) and r['gpu']==i and r['rep']==0
   rows.append(r);req.extend(w);indices.extend(x['index'] for x in w)
 assert sorted(indices)==list(range(104))
receipt(q/'batches.csv.gz',csvb(rows));receipt(q/'requests.csv.gz',csvb(req))
receipt(q/'coverage.csv',csvb(states))
receipt(q/'SHA256SUMS',''.join(sig(p.read_bytes())+'  '+p.name+'\n' for p in sorted(q.iterdir())).encode())
archive=q.with_suffix('.zip')
with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED) as z:
 for p in sorted(q.iterdir()):z.write(p,q.name+'/'+p.name)
print('verified',len(rows),len(req),sig(archive.read_bytes()))

