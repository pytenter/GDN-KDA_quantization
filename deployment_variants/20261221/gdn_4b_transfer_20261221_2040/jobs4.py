import hashlib,json,os,sys,subprocess,time
from pathlib import Path
from itertools import product
def rd(f):return json.loads(Path(f).read_bytes())
def dump(p,d):
 p=Path(p);tmp=p.with_suffix('.saving');tmp.write_text(json.dumps(d,sort_keys=True));tmp.replace(p)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
Q=rd('questions.json')
def go(name,i,mode,limit,jobs,cfg='config.json'):
 name=name+str(i)
 for d in ['ops','out','plans']:Path(d).mkdir(exist_ok=True)
 task=dict(band=Q[jobs[0][0]]['band'],device=i,mode='test',jobs=jobs,methods=list(dict.fromkeys(m for k,m in jobs)),rep=0,keys=list(dict.fromkeys(k for k,m in jobs)))
 t=Path(f'plans/{name}.json')
 deps=[cfg,'input-tokens.json','new-test.json','execute.sh']+[str(x) for x in sorted(Path('src').glob('*.py')) if x.name!='fork4.py' or mode in ('q4fork','q4cost')]
 if mode in ('q4fork','q4cost'):deps.append('anchors.json')
 desc=dict(device=i,mode=mode,limit=limit,name=name,task=task,hashes={n:sha(n) for n in deps})
 proof=t.with_suffix('.sources')
 if t.exists():assert rd(proof)==json.loads(json.dumps(desc))
 else:
  dump(t,{name:task});dump(proof,desc);t.with_suffix('.sha').write_text(sha(proof)+'\n')
 op=Path('ops')/name
 r=Path('out')/name
 if op.with_suffix('.done').exists():
  assert rd(r/'complete.json')['requests']==len(jobs)
  return
 if r.exists():
  if not (r/'manifest.json').exists():r.rename(r.with_name(name+'.prior.'+str(time.time_ns())))
  else:
   assert rd(r/'manifest.json')['protocol']==sha(proof)
   print('resume valid receipts',name,flush=True)
 cmd=['bash','execute.sh',str(i),name,mode,str(limit),cfg]
 print(time.ctime(),'start',name,len(jobs),flush=True)
 with op.with_suffix(f'.{time.time_ns()}.log').open('w') as f:
  s=time.time();rc=subprocess.call(cmd,stdout=f,stderr=subprocess.STDOUT)
  dump(f.name+'.json',dict(cmd=cmd,status=rc,start=s,elapsed=time.time()-s))
 if rc:raise RuntimeError((name,rc))
 assert rd(r/'complete.json')['requests']==len(jobs)
 dump(op.with_suffix('.done'),dict(done=True,protocol=sha(proof)))
 print(time.ctime(),'done',name,flush=True)
def screen(i):return [k for k,v in Q.items() if v['gpu']==i]
def p0(i,prefix):
 k=screen(i)[0 if i==0 else 3]
 go(prefix+'ar',i,'ar',96,[(k,'ar')])
 go(prefix+'spec',i,'p1check',96,[(k,m) for m in ['fixed1','fixed3','fixed5','fixed15','linear11']])
if __name__=='__main__':p0(int(sys.argv[1]),sys.argv[2])
