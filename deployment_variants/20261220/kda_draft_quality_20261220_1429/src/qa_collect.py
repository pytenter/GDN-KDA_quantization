"""Offline scoring after independent proposal seals, never called in the proposer."""
import os,hashlib
from pathlib import Path
from runner import read,put,ids,rows
from split_plan import make_anchors
def longest(a,b):
 assert len(b)>=len(a)
 return next((i for i,x in enumerate(a) if x!=b[i]),len(a))
def validate(doc,key,x,q,panel,ref):
 op=Path('ops')/doc['attempt']
 ar=read(Path('raw/AR')/(key+'.json'))
 y=ar['ids']
 assert doc['ids']==y and doc['finish']==ar['finish']
 trace=doc['trace']['rounds']
 assert all(z['ext_split']==16 and z['fold']==1 and z['w']==z['k']+1==z['rows'] for z in trace)
 assert sum(z['N'] for z in trace)==len(y)-1
 starts=[z['before'] for z in trace]
 assert starts==sorted(set(starts))
 if q=='A':
  assert all(z['k']==3 for z in trace)
  assert len(trace)==int(ref['rounds']),(key,len(trace),ref['rounds'])
  assert set(int(p['anchor']) for p in panel)=={v for k,v in make_anchors(starts).items() if k.startswith('oct') and len(y)>v+16}
  if panel:
   ft=read(op/(key+'.capture.json'))
   assert ft['prefill_rows']==len(x) and ft['limit']==max(int(p['context']) for p in panel)
   assert ft['verified_rows']+len(x)==ft['limit']
  label={int(z['anchor']):z for z in rows('fixed/labels.csv') if z['key']==key and z['oct']==z['strict']=='1' and z['k']=='15'}
 for j,p in enumerate(sorted(panel,key=lambda x:int(x['anchor']))):
  a=int(p['anchor'])
  assert a in starts
  ok=read(op/(f'{key}-{a}.ok'));assert ok['restored'] and ok['full']==(j==0)
  for k in ([15,1,3,5] if j==0 else [15]):
   name=f'{key}-{a}-{k}'
   s=read(op/(name+'.seal'));c=read(op/(name+'.check'))
   assert s['q']==c['q']==q and s['key']==c['key']==key and s['anchor']==c['anchor']==a and s['bonus']==c['bonus']==y[a-1]
   assert s['prefix_sha']==c['prefix_sha']==p['prefix_sha']==ids(x+y[:a])
   assert int(p['context'])==s['context']==c['context']==len(x)+a-1
   assert len(s['ids'])==k and ids(s['ids'])==c['proposal_sha']==s['sha']
   l=longest(s['ids'],y[a:a+k])
   assert l==c['accepted'] and c['emitted']==y[a:a+l+1],(q,name,l,c['accepted'])
   if q=='A' and k==15:
    assert int(label[a]['L'])==l and label[a]['candidate_sha']==s['sha'],(key,a,l,s['sha'],label[a]['candidate_sha'])
