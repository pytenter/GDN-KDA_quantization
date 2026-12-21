"""Short natural greedy requests. Executed only in the private SGLang runner."""
from lib4 import *
from runner import dest
from qs_policy import Feedback
def verify_req(d,g,key,label,tag,cap,package,data,meta):
 trace(d,g)
 a=read(FZ/'raw/AR'/(key+'.json'))
 assert d['rid']==f'p2:{key}:{label}:{tag}' and d['cap']==cap
 assert d['input_sha']==meta[key]['ling_sha256']==a['input_sha']
 assert d['ids']==a['ids'][:cap] and d['n']==min(cap,a['n'])
 if a['n']<cap:assert d['finish']==a['finish']
 if a['n']>cap:assert d['finish']['type']=='length'
 if a['n']==cap:assert d['finish']['type'] in ('length','stop')
 rs=d['trace']['rounds'];r=rs[0]
 assert r['group']==label and r['package']==package
 assert r['controller']==(None if label=='Native3' else 'Q')
 f=meta[key]['fold'];b=band(meta[key]);v=data['arms'][label];kind=v['kind']
 if label not in ('Native3','Segmented3'):assert r['bound']==[key,'C3',f,b]
 if kind=='online':
  c=read(D/'bundle/models.json')[f]['prices'][b]['charge']
  feedback=Feedback(data['prior'][f][b],c,v['epsilon'],key,tag)
 for r in rs:
  k=r['k'];acts=r.get('actions',[])
  assert r['draft']==r['extend']==r['fold']==1 and r['target_launch']==k+1
  if label!='Native3':assert r.get('staged',1)==k
  if label in ('Native3','Segmented3'):assert not acts and k==3
  elif kind=='online':
   assert not acts and feedback.select()==(k,r['greedy'],r['explore'])
   feedback.observe(k,r['L'])
  else:
   m0=v['m'] or 1;assert acts
   if kind in ('S','probe'):assert len(acts)==1
   for i,(m,best,op,n) in enumerate(acts):
    assert m==m0 and m<=best<=15
    if op=='CHECK':
     assert i<len(acts)-1 and n in (1,2) and m+n<15
     if kind=='Strict':assert best>m and n==1
     m0+=n
    else:
     assert i==len(acts)-1 and n==k
     if kind=='probe':assert op=='FORCE' and k==3
     else:
      assert op=='LOCK' and best==k
      if kind=='Strict':assert k==m or (m,k)==(14,15)
   assert acts[-1][2] in ('LOCK','FORCE')
def run_all(stage,todo,g,run,inputs,meta):
 m=md();assert len(inputs)==len(m)==32
 gate=read(dest/'gate43.json');pkg=sha(D/'bundle/models.json')
 assert gate['pinned'] and gate['package']==pkg
 data=read(D/'control.json');assert sha(D/'control.json')==read(D/'protocol.json')['control']
 # Warm up exactly on a panel input. Do not use the confirmation panel for screening.
 keys=set(j['key'] for j in todo)
 warm=min((key for key in keys if read(FZ/'raw/AR'/(key+'.json'))['n']>=64),key=lambda key:(len(inputs[key]),key))
 for k in range(1,16):
  d=run(warm,str(k),'heat',24);trace(d,g)
  x=run(warm,'warmseg',f'w{k}',24);trace(x,g)
  assert x['ids']==d['ids'] and all(r['k']==k for r in d['trace']['rounds']+x['trace']['rounds'])
 labels=set(j['method'] for j in todo)
 for label in sorted(labels.intersection({'Native3','Segmented3','D','D0','Strict1a60','Strict2a80','Strict3a100','S2w20','S3w20','Feed5','Feed0','Probe2','Probe3'}) if len(labels)>4 else labels):
  d=run(warm,label,'heat',48);verify_req(d,g,warm,label,'heat',48,pkg,data,m)
 put(dest/'hot.json',dict(package=pkg,depths=list(range(1,16)),end=time.time()))
 for i,j in enumerate(todo):
  key=j['key'];label=j['method'];rep=int(j['rep']);cap=int(j['cap']);tag=f'r{rep}'
  unit=f'{key}-{label}-{rep}'
  if sealed(stage,unit):continue
  d=run(key,label,tag,cap)
  verify_req(d,g,key,label,tag,cap,pkg,data,m)
  path=dest/(d['rid']+'.json')
  seal(stage,unit,dest,[path,dest/('trace-'+d['rid']+'.json')],key=key,method=label,rep=rep,package=pkg,doc=str(path.relative_to(D)),n=d['n'],rounds=len(d['trace']['rounds']),seq=int(j['seq']))
  print('QS SEALED',stage,i+1,unit,flush=True)
