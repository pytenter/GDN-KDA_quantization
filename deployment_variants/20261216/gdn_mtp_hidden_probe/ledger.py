from common import *
from portable import files
import sys,platform,scipy,torch,matplotlib
roots=[('source',S),('results',O),('run/input',I),('run/fit',U/'fit'),('run/cost_inputs',U/'cost_inputs')]
manifest=dict(name='GDN MTP Hidden State Probe',protocol=read(S/'protocol.json'),gpu=read(O/'execution.json'),cpu=dict(Python=sys.version.split()[0],platform=platform.machine(),numpy=np.__version__,scipy=scipy.__version__,torch=str(torch.__version__),matplotlib=matplotlib.__version__),git_head='661aa79a7c4fa2cb0111a2b64b2b7d6b6106e00a',prior_source='301d07f22ce8330359eb36bf5b6c39caee302049',worktree='Uncommitted isolated source. See per-file hashes.',freeze=read(I/'freeze.json'),checks=read(O/'integrity.json'))
dump(U/'manifest.json',manifest);dump(O/'manifest.json',manifest)
audit=[]
for root0,folder in roots:
 for f in files(folder):
  if f.name=='artifacts.csv':continue
  audit.append(dict(path=root0+'/'+str(f.relative_to(folder)),bytes=f.stat().st_size,sha256=sha(f)))
for f in U.glob('*.npz'):audit.append(dict(path='run/'+f.name,bytes=f.stat().st_size,sha256=sha(f)))
write(O/'artifacts.csv',audit)
