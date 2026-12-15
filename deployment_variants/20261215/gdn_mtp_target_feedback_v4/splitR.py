from prepare import *
from plan import write
from hashlib import sha256
import pyarrow.parquet as pq,collections,sys
from pathlib import Path
P=Path("panel2");P.mkdir(exist_ok=True)
v=Path("v3/panel")
def save(n,x):
    f=P/(n+".json")
    if f.exists():assert read(f)==x
    else:write(f,x)
    return file_hash(f)
q=read(v/"new-test.json")
input0=read(Path('input-tokens.json'));old=read(v/"input-tokens.json")
exclude=read(v/"excluded.json")
raw=read(Path('panel/metadata.json'))
seen=set(read(f)['key'] for f in Path('v3/results').glob('*-core-*/requests/*.json'))
# Treat abandoned requests with a durable trace as touched too.
seen.update(f.stem.split(':')[2] for f in Path('v3/results').glob('*-core-*/rounds/early:*:v3-*.json'))
roles=collections.Counter();meta={};new=[];data={};tasks={}
for k,r in raw.items():
    if r['role'] in ('pilot','extend'):
        meta[k]=dict(r,text=input0[k]['text_sha256']);roles[(r['group'],r['role'])]+=1
for g in DATASETS:
    path=(Path('inputs')/(g+'.json')).resolve().parents[1]
    path=(path if g=='speed8' else path/'historical-32k')/'inputs'/('throughput_'+g[5:]+'k.parquet')
    assert file_hash(path)==read(v/'inventory.json')[g]['parquet_sha']
    table=pq.read_table(path,columns=['turns','question_id','category','sub_category']).to_pylist()
    cats={r['question_id']:r for r in table}
    candidates=[p for p in q['prompts'] if p['group']==g]
    if g=='speed32' and len(old)>len(q['prompts']):
        from transformers import AutoTokenizer
        tok=AutoTokenizer.from_pretrained('models/Qwen3.5-9B',local_files_only=True)
        more={r['input_sha256']:k for k,r in old.items() if k.startswith('v3-speed32') and int(k.split('-')[-1])>=112}
        sha=lambda s:sha256(s.encode()).hexdigest()
        for p in sorted(table,key=lambda p:sha('gdn-utility-v3-20261215:'+p['question_id'])):
            if p['category']!='low_entropy' or len(p['turns'])!=1:continue
            t=p['turns'][0]
            if p['question_id'] in exclude['ids'] or sha(t) in exclude['texts']:continue
            if sha('gdn-utility-v3-20261215:'+p['question_id'])<=sha('gdn-utility-v3-20261215:'+candidates[111]['prompt_id']):continue
            rendered=tok.apply_chat_template([dict(role='user',content=t)],tokenize=False,enable_thinking=False,add_generation_prompt=True)
            ids=tok(rendered,add_special_tokens=False).input_ids
            h=ids_hash(ids)
            if h not in more:continue
            key=more[h];assert ids==old[key]['input_ids']
            candidates.append(dict(key=key,group=g,index=int(key.split('-')[-1]),role='test',prompt_tokens=len(ids),prompt_id=p['question_id'],input_sha256=h,text_sha256=sha(t),rendered_sha256=sha(rendered)))
        assert len(candidates)==122
    for p in sorted(candidates,key=lambda x:x['index']):
        k=p['key'];a=old[k];role='touched' if k in seen else p['role']
        cat=cats[p['prompt_id']]
        assert sha256(cat['turns'][0].encode()).hexdigest()==p['text_sha256']
        assert ids_hash(a['input_ids'])==p['input_sha256'] and p['text_sha256'] not in exclude['texts'] and p['prompt_id'] not in exclude['ids']
        i=roles[(g,role)];roles[(g,role)]+=1
        meta[k]=dict(id=p['prompt_id'],text=p['text_sha256'],group=g,idx=i,category=cat['sub_category'],role=role,sha=p['input_sha256'],length=len(a['input_ids']))
        if role=='touched':continue
        data[k]=a;new.append(dict(p,role=role,index=i,task=cat['sub_category']))
        for rep in range(2 if role=='dev' else 3):
            dev=(i+rep)%2
            name=f'{role}-r{rep}-g{dev}'
            tasks.setdefault(name,dict(rep=rep,mode=role,device=dev,keys=[]))['keys'].append(k)
for v1 in ('id','text','sha'):assert len(set(x[v1] for x in meta.values()))==len(meta)
base=read(v/'tasks.json')
for name,t in tasks.items():
    if name.startswith('dev'):assert set(t['keys'])==set(base[name]['keys'])
h={}
for name,obj in [('metadata',meta),('tasks',tasks),('input-tokens',data),('new-test',dict(q,prompts=new,formal='clean eligible pool, freeze size after dev')),('touched',sorted(seen))]:
    h[name+'.json']=save(name,obj)
save('seal',h);print(roles,len(seen),flush=True)

