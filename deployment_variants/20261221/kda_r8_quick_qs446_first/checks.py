"""Runs without models or GPUs. No synthetic results are used in experiment tables."""
from plan import *
from qs_policy import Feedback,drive
from types import SimpleNamespace
from report import summary
def paths():
 pts=readrows(ROOT/'panel.csv');vs=variants()
 assert vs==json.loads((ROOT/'variants.json').read_bytes())
 assert len(set(z['key'] for z in pts))==16
 for phase,names,size in [('screen',list(vs),352),('confirm',['Native3','Feed0','S2a80'],48)]:
  j=jobs(pts,phase,names);assert len(j)==size
  assert len(set((r['key'],r['method'],r['rep']) for r in j))==size
  if phase=='screen':assert [{k:str(v) for k,v in z.items()} for z in j]==readrows(ROOT/'jobs.csv')
  for card in CARDS:
   for band in BANDS:
    assert {p['entropy'] for p in pts if p['phase']==phase and p['card']==card and p['band']==band}=={'high','low'}
  if phase=='confirm':
   for card in CARDS:
    a=[(q['key'],q['method']) for q in j if q['card']==card and q['rep']==1]
    b=[(q['key'],q['method']) for q in j if q['card']==card and q['rep']==2]
    assert a==b[::-1]
  f=[dict(r,n=101,decode_n=100,decode_ns=900 if r['method']=='S2a80' else 1000,total_ns=1200,input_sha='a',output_sha='b',rounds=25,k4plus=0,sum_k=75,hit4=0,explore=0,reads=0,**{f'k{i}':25*(i==3) for i in range(1,16)}) for r in j]
  board,detail,short=summary(f,names)
  assert short[0]=='S2a80' and abs(board[0]['overall_pct']-100/9)<1e-8 and len(detail)==4*len(names)
  try:summary(f[:-1],names)
  except AssertionError:pass
  else:raise AssertionError('unpaired accepted')
def simulated():
 vs=variants();n=0
 for name,v in vs.items():
  if v['kind']=='parent':continue
  for goal in range(1,16):
   seen=[1];read=[]
   def stage(a,b):
    assert seen[-1]==a==b-1;seen.append(b)
   def decide(on,key):
    _,m,stride=key
    assert seen[-1]==m and m==stride+(read[-1] if read else 0)
    read.append(m);return max(m,goal)*257
   on=SimpleNamespace(kind=name,seg=SimpleNamespace(stage=stage),quick={'arms':vs},cur={'actions':[]})
   if v['kind']=='online':on.feedback=Feedback([.5]*15,[.3*i for i in range(15)],v['epsilon'],'t','r1')
   k=drive(on,decide);assert k==seen[-1] and 1<=k<=15
   if v['kind']=='online':
    assert not read;on.feedback.observe(k,min(k,goal))
   else:
    assert read[0]==v['m'] and k==(3 if v['kind']=='probe' else max(v['m'],goal))
    assert read==(list(range(v['m'],min(14,k)+1)) if v['kind']=='Strict' else [v['m']])
   n+=1
 for e in (0.,.05):
  a=Feedback([.1]*15,[i*.45 for i in range(15)],e,'t','r1')
  for i in range(1000):
   prev=list(a.den);k,g,x=a.select();assert k==(15 if x else g)
   a.observe(k,min(k,i%16))
   assert prev[k:]==a.den[k:]
   for j in range(k):assert a.den[j]-prev[j]==(1 if j<g else 20)
   assert all(0<=p<=d for p,d in zip(a.pos,a.den))
 print('PASS: 352 + 48 schedule, matching and ranking,',n,'mock paths, 2000 feedback updates')
if __name__=='__main__':paths();simulated()
