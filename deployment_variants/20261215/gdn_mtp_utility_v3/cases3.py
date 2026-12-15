from pathlib import Path
from prepare import read,file_hash
from plan import write
from hashlib import sha256
from collections import Counter
import pyarrow.parquet as pq
dir=Path('panel')
seal=read(dir/'seal.json')
for n,h in seal.items():assert file_hash(dir/n)==h
doc=read(dir/'new-test.json')
x=read(dir/'excluded.json')
p=doc['prompts']
for k,f in [('prompt_id','ids'),('text_sha256','texts'),('input_sha256','tokens')]:
 assert len({r[k] for r in p})==len(p) and not set(x[f])&{r[k] for r in p}
schedule={};meta={}
for g in ['speed8','speed32']:
 d=(Path('old/inputs')/(g+'.json')).resolve().parents[1]
 src=(d if g=='speed8' else d/'historical-32k')/'inputs'/('throughput_'+g[5:]+'k.parquet')
 assert file_hash(src)==read(dir/'inventory.json')[g]['parquet_sha']
 cats={v['question_id']:v for v in pq.read_table(src,columns=['question_id','sub_category','difficulty','category']).to_pylist()}
 for r in p:
    if r['group']!=g:continue
    z=cats[r['prompt_id']]
    assert z['category']=='low_entropy'
    meta[r['key']]=dict(group=g,idx=r['index'],id=r['prompt_id'],length=r['prompt_tokens'],sha=r['input_sha256'],category=z['sub_category'],difficulty=z['difficulty'])
    for rep in range(2 if r['role']=='dev' else 3):
        mode='dev' if r['role']=='dev' else ('core' if r['index']<80 else 'extend')
        dev=(r['index']+rep)%2
        key=f'{mode}-r{rep}-g{dev}'
        schedule.setdefault(key,dict(rep=rep,mode=mode,device=dev,keys=[]))['keys'].append(r['key'])
print(Counter(str(r['category']) for r in meta.values()),Counter((r['role'],r['group']) for r in p))
for name,part in schedule.items():
 part['keys'].sort(key=lambda k:sha256(('v3-stage:'+name+k).encode()).hexdigest())
 assert len(part['keys'])==dict(dev=16,core=64,extend=32)[part['mode']]
for f,data in [('tasks',schedule),('metadata',meta)]:
 path=dir/(f+'.json')
 if path.exists():assert read(path)==data
 else:write(path,data)
