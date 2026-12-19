"""Pair on requests, reverse all methods in the second repetition."""
from pathlib import Path
from runner import dest,read,put,mode,h,ids
import os,subprocess,time
def health():
 r=subprocess.check_output(['nvidia-smi','-i',os.environ['P2_GPU_UUID'],'--query-gpu=temperature.gpu,clocks.sm,clocks.mem,power.draw,memory.used','--format=csv,noheader,nounits'],text=True).strip()
 return [float(v) if v.strip() not in ('N/A','[N/A]') else -1 for v in r.split(',')]
def sig():
 fs=sorted(Path('src').glob('*.py'))+[Path('src/single.sh'),Path('frozen/short.json')]+[Path('results')/x for x in ['assets.json','inputs.csv','protocol.json','anchors.json','models.json']]
 if mode=='closed':fs.append(Path('frozen/eligible.json'))
 return h(str([(str(x),h(x.read_bytes())) for x in fs]).encode())
def tasks(meta,methods,closed):
 by={(r['group'],r['entropy'],int(r['fold']),int(r['order'])):r for r in meta}
 assert len(by)==len(meta)==32
 order=[]
 cells=[('speed32','high'),('speed8','low'),('speed32','low'),('speed8','high')]
 if closed:cells=cells[::2]
 for j in range(8):
  c=cells[j%len(cells):]+cells[:j%len(cells)]
  for i,(g,e) in enumerate(c):
   r=by[g,e,j%4,2*(j%4)+j//4]
   order.append(r)
 for rep in (1,2):
  for i,r in enumerate(order if rep==1 else reversed(order)):
   idx=(i if rep==1 else len(order)-i-1)
   shift=(idx//len(cells)+cells.index((r['group'],r['entropy'])))%len(methods)
   a=methods[shift:]+methods[:shift]
   for m in (a if rep==1 else reversed(a)):
    yield r['key'],m,rep
def execute(run,meta,order):
 from execution import verify
 closed=mode=='closed'
 methods=['P2','DF0']+read('frozen/eligible.json') if closed else ['Native2','P2']
 jobs=list(tasks(meta,methods,closed));s=sig()
 assert len(jobs)==len(set(jobs))==(32 if closed else 64)*len(methods)
 put(dest/'plan.json',dict(jobs=jobs,signature=s))
 def check(doc,key,m,cap):
  verify(doc,key,'B' if m=='Native2' else 'Q')
  for r in doc['trace']['rounds']:
   if m in ['Native2','P2']:assert r['k']==2 and not r.get('actions')
   elif m=='DF0':assert r['k'] in (1,2) and len(r['actions'])==1
   else:assert r['k'] in (2,3) and len(r['actions'])==1
  assert doc['cap']==cap
 def trial(k,m,tag,cap):
  doc=run(k,2 if m=='Native2' else 'Q',m+'-'+tag,cap)
  check(doc,k,m,cap)
  return doc
 for j,key in enumerate([order[0],order[1] if not closed else order[0]]):
  for m in (methods if j==0 else reversed(methods)):trial(key,m,'warm'+str(j),48)
 put(dest/'warm.json',dict(ok=True))
 for num,(key,m,rep) in enumerate(jobs):
  path=Path('raw')/f'{mode}-{key}-{m}-{rep}.json';ok=path.with_suffix('.sha')
  if ok.exists():
   a=read(ok);assert a['sig']==s and a['sha']==h(path.read_bytes())
   check(read(path),key,m,4096);continue
  assert not path.exists()
  a=health();start=time.time()
  x=trial(key,m,str(rep),4096)
  x.update(start=start,pre=a,post=health(),method=m,rep=rep,seq=num,key=key)
  put(path,x);put(ok,dict(sig=s,job=dest.name,sha=h(path.read_bytes())))
  print('SEALED',mode,num+1,key,m,rep,x['n'],round(x['decode_n']*1e9/x['decode_ns'],2),flush=True)
 put(dest/'pass.json',dict(ok=True,n=len(jobs)))
