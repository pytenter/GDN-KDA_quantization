"""Recheck old same-device raw receipts and compare termination, length and duplicate four-grams."""
import json,csv,hashlib,struct,sys,statistics
from pathlib import Path
root,out=map(Path,sys.argv[1:]);src=out/'receipts'
rd=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
fold=rd(root/'folds.json')
original=rd(src/'original.json')
for p,k in [('frozen.sha256','main'),('config.json','config'),('input-tokens.json','ids'),('folds.json','folds')]:assert sha(root/p)==original[k]
cases=[];summary=[]
for d in range(2):
 rows=rd(src/('panel%d_rows.json'%d))
 costs=rd(src/('panel%d_cost.json'%d))
 for a,b in zip(rows,costs,strict=True):
  assert a['raw_sha']==b['new_source']
  g,k,m=a['band'],a['key'],a['method']
  assert fold[k]['group']==g and b['prior_rep']==(d^fold[k]['device'])
  ref=root/'out'/f"{g}-{'ar'if m=='ar'else 'hi'}-{d}-{b['prior_rep']}"
  path=ref/'requests'/f"early:{g}:{k}:{m}:{b['prior_rep']}.json"
  x=rd(path);v=x['ids'];hash_ids=hashlib.sha256(struct.pack('<%dI'%len(v),*v)).hexdigest()
  assert sha(path)==b['old_source'] and sha(ref/'manifest.json')==b['old_manifest']
  assert x['output_sha256']==hash_ids==a['original_sha'] and x['input_sha256']==a['input_sha256']
  assert len(v)==a['old_n'] and x['finish']==a['old_end'] and x['decode_seconds']==a['old_time']
  assert a['old_cmp']['first']==b['common']+1 and v[b['common']]==a['old_cmp']['right']
  if m!='ar':assert x['rounds_sha256']==sha(ref/'rounds'/path.name)
  dup=1-len({tuple(v[i:i+4])for i in range(len(v)-3)})/(len(v)-3) if len(v)>=4 else 0.
  cases.append(dict(group=g,key=k,device=d,method=m,first=b['common']+1,old_n=len(v),new_n=a['output_tokens'],old_eos=int(x['finish']['type']=='stop'),new_eos=int(a['finish']['type']=='stop'),old_dup=100*dup,new_dup=100*a['dup4'],old_receipt=sha(path),new_receipt=a['raw_sha']))
assert len(cases)==len({(v['key'],v['device'],v['method'])for v in cases})==512
for g in ['speed8','speed32','all']:
 for m in ['ar','fixed3','linear11','lean11']:
  r=[x for x in cases if x['method']==m and (g=='all'or x['group']==g)]
  assert len(r)==2*len({x['key']for x in r})
  a=[x for x in r if x['device']==0];b=[x for x in r if x['device']==1]
  assert sorted((x['key'],x['first'],x['old_n'],x['new_n'],x['old_dup'],x['new_dup']) for x in a)==sorted((x['key'],x['first'],x['old_n'],x['new_n'],x['old_dup'],x['new_dup'])for x in b)
  summary.append(dict(group=g,method=m,unique=len(a),median_first=statistics.median(x['first']for x in a),
    eos_to_cap=sum(x['old_eos']>x['new_eos']for x in a),cap_to_eos=sum(x['new_eos']>x['old_eos']for x in a),
    **{key:statistics.mean(x[key] for x in a)for key in ['old_n','new_n','old_dup','new_dup']}))
for name,data in [('prior_quality',summary),('prior_receipts',cases)]:
 with (out/(name+'.csv')).open('w',newline='')as f:
  w=csv.DictWriter(f,list(data[0]));w.writeheader()
  for r in data:w.writerow({k:format(v,'.3f')if type(v)==float else v for k,v in r.items()})
print('verified historical files',len(cases))
