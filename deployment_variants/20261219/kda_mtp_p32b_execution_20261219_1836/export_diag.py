from shared import *
from pathlib import Path
import sys
def main(f,d):
 assert read(f/'pass.json')=={'ok':True,'n':16} and int((f/'exit.rc').read_text())==0
 env=read(f/'manifest.json');match=read('ops/finalo01/manifest.json')
 assert all(env[k]==match[k] for k in ('argv','torch','gpu','uuid','triton','sglang','cuda','numeric','splits'))
 files=sorted(f.glob('*.diag'));assert len(files)==16
 docs=[]
 for p in files:
  z=read(p);assert z['verified']==2 and len(z['fields'])==17 and all(len(t)==17 for t in z['data'])
  assert set(z)=={'key','output_sha','verified','fields','data'}
  docs.append(dict(z,digest=sha(p)))
 save(d/'numerical_replay.jsonl.gz',docs)
 (d/'hist01.sha').write_bytes((f/'source.sha').read_bytes())
 put(d/'numerical_run.json',dict(label='untimed OF2 replay',exit=0,matched_env=True,log=sha(f/'engine.log'),source=sha(f/'source.sha'),archive=sha(f/'source.tgz'),device=hashlib.sha256(env['uuid'].encode()).hexdigest()))
 print('Verified',len(files),sum(len(z['data']) for z in docs))
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]))
