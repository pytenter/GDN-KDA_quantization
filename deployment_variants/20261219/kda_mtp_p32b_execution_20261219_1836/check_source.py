from shared import *
import sys
def check(d,code):
 def env(s):return read(d/(s+'_environment.json'))
 reference=env('natural')[0]
 checked=[]
 for s in ('natural','probe','opt','closed'):
  if not (d/(s+'_environment.json')).exists():continue
  for v in env(s):
   assert all(reference[n]==v[n] for n in ['argv','gpu','device','torch','triton','sglang','cuda','numeric','route','weights'])
   assert v['exit']=='0',v['exit']
   sig=d/(v['tag']+'.sha')
   assert sha(sig)==v['source']
   layers=['src']+(['probe'] if s!='natural' else [])+(['optimized'] if s in ('opt','closed') else [])
   for line in sig.read_text().splitlines():
    a,rel=line.split()
    basename=Path(rel).name
    path=next(code/p/basename for p in reversed(layers) if (code/p/basename).is_file())
    assert a==sha(path),(a,path)
   checked.append(dict(phase=s,tag=v['tag'],files=len(sig.read_text().splitlines()),device=v['device'],code=v['source'],env_match=1,exit=v['exit']))
 write(d/'sessions.csv',checked)
 print('source verified',[(x['tag'],x['files']) for x in checked])
if __name__=='__main__':check(Path(sys.argv[1]),Path(__file__).parent)
