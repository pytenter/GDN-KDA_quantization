"""Single read of this study only. No GPU control or unaudited result credit."""
from pathlib import Path
import time,json,subprocess
root=Path(__file__).resolve().parent
def status():
 def data(p,default=None):return json.loads(p.read_bytes())if p.is_file()else default
 now=time.time()
 state=data(root/'state.json',{})
 print(time.strftime('%Y-%m-%d %H:%M:%SZ',time.gmtime(now)),state.get('event','qualifying'),state.get('name',''),str(state.get('error',''))[:140])
 print(subprocess.check_output('nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used --format=csv,noheader'.split(),text=True).strip())
 sealed=0;active=[]
 for f in sorted((root/'out').iterdir()):
  if (f/'SEALED').exists():
   sealed+=1;continue
  manifest=data(f/'manifest.json',{})
  req=list((f/'requests').glob('*.json'));cross=list((f/'cross').glob('*.json'))
  log=root/(f.name+'.log');rc=f.with_name(f.name+'.rc');c=root/(f.name+'.rc')
  lines=log.read_bytes().splitlines()if log.exists() else []
  hint=next((x.decode(errors='replace') for x in reversed(lines) if x.startswith((b'EARLY_WARM',b'BLOCK_DONE',b'EARLY_ONLINE',b'AssertionError:',b'RuntimeError:',b'ValueError:',b'Traceback'))),'loading/graphs')
  print(f.name,'rc',c.read_text().strip()if c.exists()else '-',len(req),'/',len(manifest.get('executions',[])),len(cross),'blocks',int(now-log.stat().st_mtime) if log.exists()else -1,'s',hint[:92])
 print('sealed',sealed)
if __name__=='__main__':status()
