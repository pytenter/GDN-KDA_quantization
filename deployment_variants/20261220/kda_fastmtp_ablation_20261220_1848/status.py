"""Read-only local status on the private host. Never imports the inference stack."""
import json,time,subprocess,shutil,os,sys
from pathlib import Path
def read(p):return json.loads(p.read_bytes())
def main():
 tr=Path('private/train')
 native=Path('private/native')
 done=sorted((read(p)['metrics'] for p in tr.glob('R*/done.json')),key=lambda x:(x['seed'],-x['L5']))
 print('UTC',time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'trained',len(done),'/34')
 for x in done[:3]: print(x['tag'],x['seed'],round(x['L5'],5),round(x['train_s'],2))
 for p in tr.glob('.partial*/trace.jsonl'):
  v=p.read_text().strip().splitlines()
  print(p.parent.name,'updates',len(v)//2)
 for p in Path('raw').glob('*'):
  if p.name!='AR':print(p.name,'quality prompts',len(list(p.glob('*.sha'))))
 ready=list(native.glob('block_*/receipt.json'))
 print('timing blocks',len(ready),'/45; official requests',32*len(ready),'/1440')
 for p in sorted(Path('ops').glob('speed*/engine.log'),key=lambda x:x.stat().st_mtime)[-1:]:
  print('most recent',p.parent.name,sum(x.startswith('BLOCK_REQUEST') for x in p.open(errors='replace')),'written')
 print('space GiB',[(f,round(shutil.disk_usage(f).free/2**30,2)) for f in ('/dev/shm',os.environ.get('KDA_DATA_ROOT','.'),'/')])
 print('exit receipts',{p.stem:p.read_text().strip() for p in Path('ops').glob('*.rc')})
if __name__=='__main__':main()
