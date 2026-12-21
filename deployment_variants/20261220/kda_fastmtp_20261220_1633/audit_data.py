"""Check each issued document against its A1 response, before training."""
import csv,os,json,sys
from collections import Counter
from pathlib import Path
import torch
from pilot import catalog,plan_for,Config
from ling_head import sha
from runner import read,put,ids
from safetensors.torch import load_file
from capture import meta
root=Path('private/features')
g,omitted=catalog(root,Config())
queue={r['id']:r for r in read('private/queue.json')}
feat=read('results/features.json')
seen=set();total=0;stops=Counter()
for split in ('train','dev'):
 for p,n,b in g[split]:
  sid=p.stem;m,_,_=meta(p)
  src=queue[sid];doc=read('private/features_ledger/'+sid+'.json')
  assert src['tree'] not in seen;seen.add(src['tree'])
  assert src['split']==doc['split']==split==m['split'] and sha(p)==doc['file']
  assert m['signature']==doc['signature']==feat['signature']
  t=load_file(p)
  x=t['ids'].tolist()
  assert n==doc['input_len'] and b==len(x) and b-n==doc['n']
  assert x[:n]==src['input_ids'] and ids(x[:n])==doc['input_sha'] and ids(x[n:])==doc['output_sha']
  assert 156895 not in x[n:-1] and ((doc['end']=='stop' and x[-1]==156895) or (doc['end']=='length' and b-n==256))
  assert t['h'].dtype==torch.bfloat16 and t['h'].shape==(b-1,1536) and torch.isfinite(t['h']).all()
  stops[split+'/'+doc['end']]+=1;total+=b-n
assert len(seen)==576 and total==feat['generated']
plan=list(plan_for(g['train'],512,16,446))
assert len(set(p for p,_ in plan))==512
out=dict(train_docs=len(g['train']),dev_docs=len(g['dev']),stop=stops,generated=total,windows=sum(len(s) for _,s in plan),labels=sum(len(s)*4 for _,s in plan),unique_labels=sum(len({b+j for b in s for j in range(4)}) for _,s in plan))
print(out);put('results/data_check.json',out)
