import os,hashlib,json,array,shutil
from pathlib import Path
from transformers import AutoTokenizer
P=Path(os.environ['O']);M=Path(os.environ['M'])
def rd(p):return json.loads(p.read_bytes())
def wr(p,v):Path(p).write_text(json.dumps(v,separators=(',',':'))+'\n')
def sh(v):return hashlib.sha256(v).hexdigest()
def hh(v):return sh(array.array('I',v).tobytes())
names={'v3-speed8':[109,88,106,93],'v3-speed32':[94,91,97,86],'he-speed8':[9,15,6,26],'he-speed32':[27,28,1,0]}
keys=[f"{g}-{i:03d}" if g.startswith('v3') else f"{g}-{i:02d}" for g,a in names.items() for i in a]
g=rd(P/'folds.json');f0=rd(P/'input-tokens.json');x=rd(P/'new-test.json');tbl={p['key']:p for p in x['prompts']}
tok=AutoTokenizer.from_pretrained(str(M),local_files_only=True)
print(type(tok).__name__,tok.eos_token_id)
cases=[];inp={};meta={}
for j,k in enumerate(keys):
 a=g[k];p=tbl[k];y=f0[k]['input_ids']
 assert a['input_sha256']==hh(y)==p['input_sha256']
 assert a['panel']=='main' and a['entropy']==('low' if j<8 else 'high')
 raw=tok.decode(y,skip_special_tokens=False,clean_up_tokenization_spaces=False)
 head='<|im_start|>user\n';end='<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
 assert raw.startswith(head) and raw.endswith(end),(k,len(raw),raw.startswith(head),raw.endswith(end))
 text=raw[len(head):-len(end)]
 a0,b0=rd(Path("trim.json"))[k];text=a0+text+b0;assert sh(text.encode())==a["text_sha256"]
 rendered=tok.apply_chat_template([dict(role='user',content=text)],tokenize=False,enable_thinking=False,add_generation_prompt=True)
 ids=tok.encode(rendered,add_special_tokens=False)
 assert hh(ids)==hh(y) and ids==y and rendered==raw
 print(k,len(y),'text exact',sh(text.encode())==a['text_sha256'],flush=True)
 ini=j%4<2
 meta[k]=dict(key=k,band=a['group'],entropy=a['entropy'],panel='screen' if ini else 'confirm',gpu=j%4 if ini else None,id=p['prompt_id'],input_sha256=hh(ids),source_text_sha=a['text_sha256'],content_sha=sh(text.encode()),n=len(ids))
 inp[k]=dict(input_ids=ids,input_sha256=hh(ids))
 cases.append(dict(p,role='test'))
assert len(inp)==16
x['prompts']=cases;x['archived_manifest']['model']='Qwen/Qwen3.5-4B'
wr('new-test.json',dict(prompts=cases,archived_manifest=x['archived_manifest'],revision=x['revision']))
wr('input-tokens.json',inp);wr('questions.json',meta)
print('input verification complete')
