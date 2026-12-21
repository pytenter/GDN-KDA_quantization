from post4 import *
from auto4 import wait
def pair(arg,tag):
 ps=[]
 for i in [0,1]:
  log=open(f'ops/{arg}{i}-{int(time.time())}.txt','a')
  ps.append(subprocess.Popen([sys.executable,'-Bu','post4.py',str(i),arg,tag],stdout=log,stderr=subprocess.STDOUT))
 status=[p.wait()for p in ps]
 assert status==[0,0],(arg,status)
 print('both passed',arg,time.ctime(),flush=True)
if __name__=='__main__':
 tag=sys.argv[1];cost=sys.argv[2]
 t=time.monotonic()
 while not Path('champions.json').is_file():
  if time.monotonic()-t>5400:raise TimeoutError('P1')
  time.sleep(5)
 lock()
 anchors()
 pair('fork',tag)
 price(tag)
 pair('cost',cost)
 for i in range(2):
  a=checkfork(i,tag);b=checkfork(i,cost,True)
  assert all([d['prefix'] for d in a]==[d['prefix'] for d in b] for _ in [0])
  for x,y in zip(a,b):
   assert x['state']==y['state'] and x['seed_hash']==y['seed_hash']
 pair('confirm','confirm')
 freeze('ALL_DONE.json',dict(fork=tag,cost=cost,plan=192,screen=128,confirm=64,champions=rd('champions.json')))
