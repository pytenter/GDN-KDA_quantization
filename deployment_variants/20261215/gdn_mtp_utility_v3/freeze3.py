from pathlib import Path
from hashlib import sha256
from prepare import ids_hash,read,file_hash
from plan import write
import json,os,collections
import pyarrow.parquet as pq
from transformers import AutoTokenizer
D=Path('old')
spec=read(D/'base/split.json')
assert spec['revision']=='fa4e669bee2a4393c56aa8ed05a7c667897f9590'
ids=set(); texts=set(); tokens=set()
def add(x):
    ids.add(x['id']);texts.add(x['text_sha256']);tokens.add(ids_hash(x['input_ids']))
for p in ['input-tokens.json','panel/input-tokens.json','previous/added-inputs.json']:
    for x in read(D/p).values():add(x)
for g in ['speed8','speed32']:
    x=read(D/f'inputs/{g}.json')
    for item in x['cases']+x['warm']:add(item)
for f in ['revisit.json','base/new-test.json','panel/new-test.json']:
    for c in read(D/f)['prompts']:
        assert c['prompt_id'] in ids and c['input_sha256'] in tokens
print('reserved',len(ids),len(tokens))
write(Path('panel/excluded.json'),dict(ids=sorted(ids),texts=sorted(texts),tokens=sorted(tokens)))
tok=AutoTokenizer.from_pretrained('models/Qwen3.5-9B',local_files_only=True)
hashkey=lambda s:sha256(s.encode()).hexdigest()
prompts=[]; data={}; inventory={}
for g in ('speed8','speed32'):
    path=(D/'inputs'/f'{g}.json').resolve().parents[1]
    if g=='speed32':path/='historical-32k'
    path=path/'inputs'/('throughput_'+g[5:]+'k.parquet')
    sp=spec['counts'][g]
    assert file_hash(path)==sp['source_sha256']
    table=pq.read_table(path);print(g,table.num_rows,table.column_names,sp['token_window'],flush=True)
    cols=[x for x in ('turns','category','question_id','task','task_type','domain','source','subcategory') if x in table.column_names]
    options=table.select(cols).to_pylist()
    cnt=collections.Counter()
    for p in sorted(options,key=lambda p:hashkey('gdn-utility-v3-20261215:'+str(p['question_id']))):
        if p['category']!='low_entropy' or len(p['turns'])!=1:continue
        q=p['question_id']; txt=p['turns'][0]; text=hashkey(txt)
        cnt['raw']+=1
        if q in ids or text in texts:cnt['prior_or_duplicate']+=1;continue
        rendered=tok.apply_chat_template([dict(role='user',content=txt)],tokenize=False,enable_thinking=False,add_generation_prompt=True)
        sequence=tok(rendered,add_special_tokens=False).input_ids
        h=ids_hash(sequence)
        if h in tokens:cnt['token_duplicate']+=1;continue
        if not sp['token_window'][0]<=len(sequence)<=min(sp['token_window'][1],40750-4096-32):
            cnt['outside']+=1;continue
        idx=cnt['selected']
        role='dev' if idx<16 else 'test'
        key=f'v3-{g}-{idx:03d}'
        cats={k:v for k,v in p.items() if k not in ('turns','question_id') and isinstance(v,str) and len(v)<80}
        prompts.append(dict(key=key,group=g,index=idx,role=role,prompt_tokens=len(sequence),prompt_id=q,input_sha256=h,text_sha256=text,rendered_sha256=hashkey(rendered),category=cats))
        data[key]=dict(input_ids=sequence,input_sha256=h)
        cnt['selected']+=1; ids.add(q);texts.add(text);tokens.add(h)
        if cnt['selected']==144:break
    inventory[g]=dict(cnt,parquet_sha=sp['source_sha256']);print(g,cnt,flush=True)
size=min(x['selected']-16 for x in inventory.values());print('common',size,flush=True)
write(Path('panel/inventory.json'),inventory)
assert size>=64
size=min(size,128)
doc=read(D/'panel/new-test.json');doc.update(prompts=[r for r in prompts if r['index']<size+16],order='SHA256(gdn-utility-v3-20261215:+question_id) ascending',source=file_hash(Path(__file__)),excluded_id_count=len(read(Path('panel/excluded.json'))['ids']),formal=size)
for name,o in [('new-test',doc),('input-tokens',data)]:
    dest=Path('panel')/(name+'.json')
    if dest.exists():assert read(dest)==o
    else:write(dest,o)
write(Path('panel/seal.json'),{x.name:file_hash(x) for x in Path('panel').glob('*.json') if x.name!='seal.json'})
