from lib4 import *
from reference import METHODS,ARMS,STEPS,route
from runner import dest
from kda_r8_one_read import public,SHA,OLD as PRIOR
from math4 import actions
old=D.parent/PRIOR
def check_live(d,key,arm,meta,package):
 first=d['trace']['rounds'][0]
 expected=None if arm=='Native3' else 'C' if arm=='C3' else 'Q'
 assert first['group']==arm and first['controller']==expected and first['package']==package
 if arm in METHODS[2:]:assert first['bound']==[key,'C3',meta[key]['fold'],band(meta[key])]
 for r in d['trace']['rounds']:
  k=r['k'];a=r.get('actions',[])
  assert r['draft']==r['extend']==r['fold']==1 and r['target_launch']==k+1
  if expected:assert r.get('staged',1)==k
  if arm=='C3':
   assert len(a)==k-1
   for i,(m,b,op) in enumerate(a):assert m==i+1 and m<=b<=15 and op==(m+1 if b<=m+1 else -1)
   assert a[-1][-1]==k
  elif arm=='Q23':assert a==[[2,k,'LOCK',k]] and k in (2,3)
  elif arm in ARMS:
   u=1
   for m,b,op,x in a:
    assert m==u and m<=b<=15
    if op=='CHECK':
     assert x in STEPS[arm] and m+x<15;u+=x
    else:assert op=='LOCK' and x==b==k;u=-1
   assert u==-1
  else:assert k==3 and not a
def check_cost(key,d,inputs,ref,mm,g,frozen,trained):
 p=read(old/'collectA/receipts'/(key+'.json'))
 op=old/'collectA/ops'/p['op']
 prior=read(old/p['doc'])
 assert [(r['before'],r['k'],r['N']) for r in prior['trace']['rounds']]==[(r['before'],r['k'],r['N']) for r in d['trace']['rounds']]
 files=[];sec=mm[key];b=band(sec);fold=sec['fold'];base=frozen[fold]
 for (q,a),label in labels().items():
  if q!=key:continue
  f=dest/f'{key}-{a}.cost';z=read(f);files.append(f)
  seed=read(op/f'{key}-{a}.inc')
  chain=read(op/f'{key}-{a}-15.seal')['ids']
  assert z['prefix_sha']==label['prefix_sha']==ids(inputs[key]+d['ids'][:a])
  assert z['seed']==seed['seed'] and z['restored'] and len(z['wall'])==(48 if trained else 45)
  for step,t in z['variants'].items():
   k=t['k']
   assert t['chain']==ids(chain[:k]) and t['L']==min(k,seed['L']) and t['n']==t['L']+1
   assert t['raw_hash']==ids(d['ids'][a:a+t['n']])
   x=[i for i in z['wall'] if i['step']==step]
   assert sorted(w['rep'] for w in x)==[1,2,3]
   assert all(w['wall_ns']>0 and w['raw_hash']==t['raw_hash'] and w['k']==k and w['graph']==g[str(k)] for w in x)
   if not trained:assert int(step)==k and min(t['events'])>0
   if step not in METHODS[2:]:continue
   assert t['bound']==[key,'C3',fold,b] and t['negative']
   p=t['seen']
   assert max(abs(x-y) for x,y in zip(p,seed['prob']))<1e-5
   if step=='Q23':assert k==ref[key,str(a)]['k']
   elif step=='C3':assert actions(p,base,b)==(k,t['actions'])
   else:
    for xx in (p,seed['prob'],p+[.321]*(15-len(p))):
     got=route(xx,base,trained[fold],b,step)
     assert got==(k,t['actions']),(key,a,step,got,t['actions'])
 assert sum(len(read(x)['fees']) for x in files)==78
 return files
def run_all(stage,todo,g,run,inputs,meta):
 m=md();assert len(inputs)==len(m)==32
 gate=read(dest/'gate43.json');assert gate['model']==SHA and gate['pinned']
 trained=None;pkg=None
 if stage not in ('price','cal'):
  trained=read(D/'bundle/models.json');pkg=sha(D/'bundle/models.json')
 assert gate['package']==pkg
 ref=public(old/'public')
 frozen=read(D/'frozen/models.json')['C3']
 warm=min(m,key=lambda k:len(inputs[k]))
 for k in range(1,16):
  d=run(warm,str(k),'heat',24);trace(d,g)
  x=run(warm,'warmseg',f'w{k}',24);trace(x,g)
  assert x['ids']==d['ids'] and all(r['k']==k for r in d['trace']['rounds']+x['trace']['rounds'])
 if trained:
  for bx in ('8K','32K'):
   key=max((k for k in m if band(m[k])==bx),key=lambda k:len(inputs[k]))
   for t in METHODS:
    d=run(key,t,'heat',80);trace(d,g);check_live(d,key,t,m,pkg)
    assert d['ids']==read(FZ/'raw/AR'/(key+'.json'))['ids'][:80]
 put(dest/'hot.json',dict(frozen=SHA,package=pkg,depths=list(range(1,16)),end=time.time()))
 for i,j in enumerate(todo):
  key=j['key'];name=j['method'];rep=int(j['rep'])
  unit=key if not rep else f'{key}-{name}-{rep}'
  if sealed(stage,unit):continue
  d=run(key,'warmseg','c15',4096) if stage=='cal' else run(key,name if rep else 'probe',f'r{rep}',4096)
  trace(d,g);match(d,key)
  files=[]
  if rep:check_live(d,key,name,m,pkg)
  elif stage=='cal':
   for r in d['trace']['rounds']:
    a=r['before'];n=r['N']
    assert r['k']==15 and len(r['prob'])==15 and all(0<=p<=1 for p in r['prob'])
    assert r['candidate'][0]==d['ids'][a-1] and r['pred'][:n]==d['ids'][a:a+n]
    assert r['L']==next((i for i in range(15) if r['candidate'][i+1]!=r['pred'][i]),15)
  else:files=check_cost(key,d,inputs,ref,m,g,frozen,trained)
  path=dest/(d['rid']+'.json')
  seal(stage,unit,dest,[path,dest/('trace-'+d['rid']+'.json'),*files],key=key,method=name,rep=rep,model=SHA,package=pkg,doc=str(path.relative_to(D)),n=d['n'],rounds=len(d['trace']['rounds']),seq=int(j['seq']))
  print('P43 SEALED',stage,i+1,unit,flush=True)
