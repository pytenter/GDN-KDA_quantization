from pathlib import Path
from hashlib import sha256
from array import array
import json,sys
base=Path(sys.argv[1]);p=base/sys.argv[2]
def read(f):return json.loads(f.read_text())
a=read(p/'new-test.json');cases=a['prompts'];z=read(p/'input-tokens.json')
e=read(base/'panel/exclude.json')
ids=set();tokens=set();texts=set()
for x in cases:
 i=x['prompt_id'];text=x['text_sha256'];v=z[x['key']]['input_ids']
 h=sha256(array('I',v).tobytes()).hexdigest()
 assert h==x['input_sha256'] and len(v)==x['prompt_tokens']
 lo,hi=(7168,10240) if x['group']=='speed8' else (30000,36590)
 assert lo<=len(v)<=hi
 assert i not in ids and h not in tokens and text not in texts
 ids.add(i);tokens.add(h);texts.add(text)
 if p.name!='pilot':
  assert i not in e['ids'] and text not in e['texts'] and h not in e['tokens'] and x['role']=='test'
for g in ['speed8','speed32']:
 assert sum(x['group']==g for x in cases)>=2,'insufficient unseen prompts for '+g
tasks=read(p/'tasks.json')
for r in range(3):
 a=[k for d in [0,1] for k in tasks[f'{d}-{r}']['keys']]
 assert sorted(a)==sorted(x['key'] for x in cases)
