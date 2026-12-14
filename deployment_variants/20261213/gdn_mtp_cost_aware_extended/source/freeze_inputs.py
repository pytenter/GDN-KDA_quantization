"""Seal a new panel before fitting v2. No generated outputs enter selection."""
import sys
from pathlib import Path
from hashlib import sha256
from collections import Counter
from prepare import read,ids_hash,file_hash
from plan import write
from pyarrow.parquet import read_table
from transformers import AutoTokenizer

def freeze(root,base):
    folder=root/"panel"
    folder.mkdir(exist_ok=True)
    previous=read(base/"split.json")
    assert previous['revision']=='fa4e669bee2a4393c56aa8ed05a7c667897f9590'
    assert file_hash(base/'input-tokens.json')==previous['inputs_sha256']
    prior=read(base/'input-tokens.json')
    ids={p['prompt_id'] for f in ('revisit','new-test') for p in read(base/(f+'.json'))['prompts']}
    texts={p.get('text_sha256') for p in prior.values()}
    hashes={ids_hash(p['input_ids']) for p in prior.values()}
    assert len(ids)==296
    for name in ['speed8','speed32']:
        raw=read(base/'inputs'/(name+'.json'))
        for p in raw['warm']+raw['cases']:
            ids.add(p['id'])
            texts.add(p['text_sha256'])
            hashes.add(ids_hash(p['input_ids']))
    tok=AutoTokenizer.from_pretrained(root/'models/Qwen3.5-9B',local_files_only=True)
    plan=read(base/'new-test.json')
    inputs={}
    plan.update(prompts=[],order='extended-mtp-holdout-v1: + question_id, SHA256 asc',
                exclude_by=['question_id','text sha256','uint32 input hash'],
                source=file_hash(base/'split.json'),excluded_id_count=len(ids))
    for group in ['speed8','speed32']:
        name='throughput_'+group[5:]+'k.parquet'
        path=(base/'inputs'/(group+'.json')).resolve().parents[1]
        if group=='speed32': path/= 'historical-32k'
        path=path/'inputs'/name
        spec=previous['counts'][group]
        assert file_hash(path)==spec['source_sha256']
        rows=read_table(path,columns=['turns','category','question_id']).to_pylist()
        index=0
        for p in sorted(rows,key=lambda r:sha256(('extended-mtp-holdout-v1:'+r['question_id']).encode()).digest()):
            if p['category']!='low_entropy' or len(p['turns'])!=1:continue
            q=p['question_id']
            text=p['turns'][0]
            t=sha256(text.encode()).hexdigest()
            if q in ids or t in texts:continue
            rendered=tok.apply_chat_template([dict(role='user',content=text)],tokenize=False,enable_thinking=False,add_generation_prompt=True)
            z=tok(rendered,add_special_tokens=False).input_ids
            a,b=spec['token_window']
            if not a<=len(z)<=min(b,40750-4096-32):continue
            h=ids_hash(z)
            if h in hashes:continue
            ids.add(q);texts.add(t);hashes.add(h)
            key=f'extended-{group}-{index:03}'
            inputs[key]=dict(id=q,input_ids=z,input_sha256=h,text_sha256=t,rendered_sha256=sha256(rendered.encode()).hexdigest())
            plan['prompts'].append(dict(key=key,group=group,index=index,prompt_id=q,prompt_tokens=len(z),input_sha256=h,text_sha256=t,role='test',archived=False,samples=[],online_priority=index<32))
            index+=1
            if index==64:break
        print(group,index,flush=True)
        assert index==64
    for name,data in [('new-test',plan),('input-tokens',inputs)]:
        dst=folder/(name+'.json')
        if dst.exists(): assert read(dst)==data
        else: write(dst,data)
    write(folder/'manifest.json',dict(files={f:file_hash(folder/f) for f in ['new-test.json','input-tokens.json']},selection_script=file_hash(Path(__file__)),prior=previous['counts']))
if __name__=='__main__':freeze(*map(Path,sys.argv[1:]))
