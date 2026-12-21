from stage4 import *
def wait(tag,timeout=2400):
 s=time.time()
 while not Path("ops/"+tag+".done").exists():
  if time.time()-s>timeout:raise TimeoutError(tag)
  time.sleep(3)
def start(prefix,spec):
 for i in (0,1):
  wait(prefix+str(i))
  wait(spec+str(i))
 summary=sum((validate0(i,prefix,spec) for i in (0,1)),collections.Counter())
 assert min(summary[k] for k in ('first','partial','full','flush','wrap','checks'))>0
 dump('p0pass.json',dict(counts=summary,ar=prefix,spec=spec))
 both('scan')
 lock()
def both(arg):
 p=[]
 for i in (0,1):
  log=open(f'ops/{arg}{i}-{int(time.time())}.txt','a')
  p.append(subprocess.Popen([sys.executable,'-Bu','stage4.py',arg,str(i)],stdout=log,stderr=subprocess.STDOUT))
 status=[x.wait() for x in p]
 assert status==[0,0],status
if __name__=='__main__':start(*sys.argv[1:3])
