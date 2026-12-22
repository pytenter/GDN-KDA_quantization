import itertools,os,csv,hashlib,json,array,sys
from pathlib import Path
from transformers import AutoTokenizer
A=Path(os.environ['A']);O=Path(os.environ['O']);M=Path(os.environ['M'])
sys.path.insert(0,'plan')
import check_plan
jobs=check_plan.plan();assert check_plan.read_csv(check_plan.JOBS)==[{k:str(v) for k,v in r.items()}for r in jobs]
rows=check_plan.read_csv(check_plan.CSV)
def rd(p):return json.loads(p.read_bytes())
def ser(p,a):Path(p).write_text(json.dumps(a,separators=(',',':'))+'\n')
def sha(s):return hashlib.sha256(s).hexdigest()
def hh(ids):return sha(array.array('I',ids).tobytes())
prev=rd(A/'questions.json')
assert len(prev)==16 and set(prev).isdisjoint(x['key'] for x in rows)
fold=rd(O/'folds.json');p1=rd(O/'new-test.json');cache=rd(O/'input-tokens.json')
book={x['key']:x for x in p1['prompts']}
assert set(cache).issubset(set(fold))
tok=AutoTokenizer.from_pretrained(str(M),local_files_only=True)
head='<|im_start|>user\n';tail='<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
padding=['','\n','\n\n',' ','  ','\n\n\n',' \n','\n ','\n\n ',' \n\n','\r\n','\r\n\r\n','\t','\n\n\n\n']
inputs={};qs={};cases=[];mapping={}
for x in rows+[dict(key='v3-speed8-109',gpu=0),dict(key='he-speed32-28',gpu=1)]:
 k=x['key'];f=fold[k];r=book[k];y=cache[k]['input_ids'];b=f['group'];assert f['panel']=='main'
 assert hh(y)==f['input_sha256']==r['input_sha256'] and len(y)==f['length']
 if k not in prev:
  assert len(y)==int(x['input_tokens']) and x['input_sha256']==hh(y) and x['entropy']==f['entropy'] and int(x['fold'])==f['fold']
  assert b=='speed'+x['context'][:-1]
 assert len(y)+4112<=40750
 source=tok.decode(y,skip_special_tokens=False,clean_up_tokenization_spaces=False)
 assert source.startswith(head) and source.endswith(tail)
 raw=source[len(head):-len(tail)]
 trim=next(((a,z)for a,z in itertools.product(padding,repeat=2) if sha((a+raw+z).encode())==f['text_sha256']),None)
 assert trim is not None,(k,'text hash')
 orig=trim[0]+raw+trim[1]
 out=tok.apply_chat_template([{'role':'user','content':orig}],add_generation_prompt=True,enable_thinking=False,tokenize=False)
 ids=tok.encode(out,add_special_tokens=False);print(k,len(y),ids==y,out==source,tok.eos_token_id);assert ids==y and out==source and tok.eos_token_id in (248044,248046)
 inputs[k]=dict(input_ids=ids,input_sha256=hh(ids))
 cases.append(dict(r,role='test'));mapping[k]=f
 qs[k]=dict(key=k,band=b,entropy=f['entropy'],fold=f['fold'],gpu=int(x['gpu']),n=len(ids),input_sha256=hh(ids),source_text_sha=f['text_sha256'],verified_text=True,absolute_start=0,absolute_end=len(ids)-1,qual=k in prev)
assert len(inputs)==34
meta=p1['archived_manifest'];meta['model']='Qwen/Qwen3.5-4B'
ser('new-test.json',dict(prompts=cases,archived_manifest=meta,revision=p1['revision']))
ser('folds.json',mapping);ser('input-tokens.json',inputs);ser('questions.json',qs)
print('verified',len(qs),'including two pre-existing qualification prompts. longest',max(x['n'] for x in qs.values()))

