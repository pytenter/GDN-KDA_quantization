from plan_selection import *
from audit import ids
import numpy as np,collections,statistics
t=B/'tr3';fit=read(B/'trained/summary.json');docs=read(t/'new-test.json')['prompts']
assert hashfile(t/'frozen.sha256')==fit['receipt']
assert len(docs)==128 and len(set(c['key']for c in docs))==128
records=[];check={k['key']:k for k in read(B/'trained/offset_audit_private.json')};assert len(check)==128
for c in docs:
 k=c['key'];g=c['group'];j=t/'out'/('collect-'+g)
 name=f'early:{g}:{k}:force15:0.json';q=read(j/'requests'/name);r=j/'rounds'/name
 assert q['protocol']==fit['receipt'] and q['rounds_sha256']==hashfile(r)and q['output_sha256']==ids(q['ids'])
 assert c['input_sha256']==q['input_sha256'] and c['role']=='train'
 b=1;z=collections.Counter()
 for i,v in enumerate(read(r)):
  assert v['before']==b and v['positions'][0]==b+c['prompt_tokens']-1
  assert v['points']==[[v['positions'][m],v['candidates'][m+1]]for m in range(14)]
  a=v['after']-b;valid=min(a,v['exposed'])
  labels=[int(x==y)for x,y in zip(v['top'][:valid],v['candidates'][1:1+valid])]
  assert labels==[int(m<v['L'])for m in range(valid)]
  assert v['top'][:a]==q['ids'][b:b+a]
  if not i:
   assert v['reprojected']==v['candidates'][2:5]==check[k]['reprojected']
   assert check[k]['labels']==(labels+[None]*3)[:3]
  z.update(rounds=1,accepted=sum(labels),first_reject=valid-sum(labels),masked=14-valid,positions=valid)
  b=v['after']
 assert b==q['output_tokens']
 records.append(dict(key=k,group=g,fold=c['fold'],input_hash=q['input_sha256'],output_hash=q['output_sha256'],seconds=q['seconds'],stop=q['finish']['type'],output=b,trace_sha=q['rounds_sha256'],**z))
assert sum(x['positions']for x in records)==fit['positions']
assert sum(x['accepted']for x in records)==fit['positives']
assert sum(x['positions']for x in records if x['fold']==0)==fit['valid_n']
assert max(fit['scores'],key=lambda x:x['rate'])['D']==fit['selected']['D']
assert max(fit['DV'],key=lambda x:x['rate'])['alpha']==fit['selected']['alpha']
import csv
with open(A/'training_audit.csv','w') as f:
 wr=csv.DictWriter(f,fieldnames=list(records[0]));wr.writeheader();wr.writerows(records)
print('All training per-token prefix masks recomputed from original request logs',len(records),fit['positions'],fit['positives'])
