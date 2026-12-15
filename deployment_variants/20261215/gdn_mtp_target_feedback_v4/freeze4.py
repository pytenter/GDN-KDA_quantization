"""P0 deterministic partition. No outcomes read during partition."""
from prepare import *
from plan import write
from collections import Counter
import pyarrow.parquet as pq
from hashlib import sha256
P=Path('panel')
v=Path('v3/panel')
parent=read(Path('revisit.json'));old=read(v/'new-test.json')
assert parent['revision']==old['revision']=='fa4e669bee2a4393c56aa8ed05a7c667897f9590'
assert parent['archived_manifest']==old['archived_manifest']
for f,h in read(v/'seal.json').items():assert file_hash(v/f)==h
a=read(Path('input-tokens.json'));b=read(v/'input-tokens.json')
items=[];tokens={};meta={};tasks={}
for g in DATASETS:
 path=(Path('inputs')/(g+'.json')).resolve().parents[1]
 path=(path if g=='speed8' else path/'historical-32k')/'inputs'/('throughput_'+g[5:]+'k.parquet')
 assert file_hash(path)==read(v/'inventory.json')[g]['parquet_sha']
 cats={r['question_id']:r for r in pq.read_table(path,columns=['question_id','sub_category','category']).to_pylist()}
 train=sorted((c for c in parent['prompts'] if c['group']==g and c['role']=='development'),key=lambda c:sha256(('v4-feedback-446:'+c['prompt_id']).encode()).digest())
 test=sorted((c for c in old['prompts'] if c['group']==g),key=lambda c:c['index'])
 assert len(train)==64 and len(test)==112
 for i,r in enumerate(train+test):
    k=r['key']; ids=(a if i<64 else b)[k]['input_ids']
    assert ids_hash(ids)==r['input_sha256'] and len(ids)+4096+16<=40750
    role='pilot' if i<32 else 'extend' if i<64 else 'dev' if i<80 else 'test'
    cat=cats[r['prompt_id']]
    assert cat['category']=='low_entropy'
    x={f:r[f] for f in ('key','prompt_tokens','prompt_id','group','input_sha256')}
    x.update(index=i,role=role,task=cat['sub_category'])
    items.append(x);meta[k]=dict(idx=i,id=x['prompt_id'],sha=x['input_sha256'],category=x['task'],length=len(ids),group=g,role=role)
    tokens[k]=dict(input_ids=ids,input_sha256=x['input_sha256'])
    for rep in range(dict(dev=2,test=3).get(role,1)):
        dev=1 if role=='pilot' else (i+rep)%2
        key=f'{role}-r{rep}-g{dev}'
        tasks.setdefault(key,dict(rep=rep,device=dev,mode=role,keys=[]))['keys'].append(k)
for f in ('prompt_id','input_sha256','key'):
 assert len(set(c[f] for c in items))==len(items),f
print(Counter((x['group'],x['role']) for x in items),Counter(c['task'] for c in items))
cfg=read(Path('v3/fit/final-controller.json'))
cfg['methods']={g:['mix4'] for g in DATASETS}
write(Path('fit/collection.json'),cfg)
paths={}
for n,x in [('input-tokens',tokens),('new-test',dict(old,prompts=items,formal='v4 96 per group')),('tasks',tasks),('metadata',meta)]:
 f=P/(n+'.json')
 if f.exists():assert read(f)==x
 else:write(f,x)
 paths[f.name]=file_hash(f)
write(P/'seal.json',paths)
