import os, json, hashlib, csv, unicodedata, array, sys
from pathlib import Path
from transformers import AutoTokenizer
from safetensors import safe_open
def h(b):return hashlib.sha256(b).hexdigest()
def dig(t):return h(array.array('I',t).tobytes())
def rd(p):return json.loads(Path(p).read_bytes())
def wr(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False)+'\n')
def tok(p):return AutoTokenizer.from_pretrained(str(p),local_files_only=True,trust_remote_code=True)
def render(tokenizer,text):return tokenizer.apply_chat_template([dict(role='user',content=text)],enable_thinking=False,add_generation_prompt=True,tokenize=False)
def main():
 base=Path(os.environ['P2_TARGET'])
 draft=Path(os.environ['P2_DRAFT'])
 q=tok(os.environ['P2_REF_TOKENIZER']);l=tok(base)
 a,b=render(q,'P2_EXAMPLE_TEXT').split('P2_EXAMPLE_TEXT')
 meta={x['key']:x for x in csv.DictReader(open('frozen/panel.csv'))}
 selected=rd('private/selected.json')
 assert set(selected)==set(meta) and len(meta)==32
 inputs={};norm=set();seen=set()
 for key,row in meta.items():
  x=selected[key];ids=x['qwen_ids']
  assert dig(ids)==row['qwen_sha256']
  s=q.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)
  assert s.startswith(a) and s.endswith(b),(key,len(a),len(b))
  raw=s[len(a):len(s)-len(b)]
  if h(raw.encode())!=x['raw_sha']:
   # Qwen trims user input on both sides. Recover only exact whitespace by the historical SHA.
   ws=['','\n','\n\n',' ','  ',' \n','\r\n','\n ','\t','\n\n\n','\n\n\n\n','    ','\n    ','\n\n    ']
   match=next((a+raw+b for a in ws for b in ws if h((a+raw+b).encode())==x['raw_sha']),None)
   if match is None:
    for form in ['NFC','NFD','NFKC','NFKD','raw']:
     u=raw if form=='raw' else unicodedata.normalize(form,raw)
     more=list(dict.fromkeys(ws+[z*i+v for z in [' ','\n','\t','\r\n'] for i in range(1,33) for v in ['','\n',' ']]))
     for pre in more:
      hh=hashlib.sha256((pre+u).encode())
      for post in more:
       z=hh.copy();z.update(post.encode())
       if z.hexdigest()==x['raw_sha']: match=pre+u+post;break
      if match is not None:break
     if match is not None:break
   if match is None: print('unresolved',key,flush=True);continue
   raw=match
  assert h(raw.encode())==x['raw_sha']==row['text_sha256'] and q(render(q,raw),add_special_tokens=False).input_ids==ids,key
  norm.add(h(' '.join(unicodedata.normalize('NFKC',raw).split()).encode()))
  text=render(l,raw);ids=l(text,add_special_tokens=False).input_ids
  inputs[key]=ids;row.update(ling_tokens=len(ids),ling_sha256=dig(ids),rendered_sha256=h(text.encode()))
  seen.add(dig(ids))
 assert len(norm)==len(seen)==32
 with safe_open(draft/'model-mtp.safetensors',framework='pt',device='cpu') as f:
  names=f.keys();assert all(n.startswith('model.layers.24.') for n in names),names[:2]
  shapes={n:f.get_slice(n).get_shape() for n in names}
 assert h((draft/'model-mtp.safetensors').read_bytes())=='43bda2b471817329b0d701e5e0c67996779b04cee377ac55205922b0cf960de6'
 cfg=rd(base/'config.json');dc=rd(draft/'config.json')
 assert cfg['vocab_size']==dc['vocab_size'] and l.eos_token_id==cfg['eos_token_id']
 wr('private/inputs.json',inputs)
 with open('results/inputs.csv','w') as f:
  w=csv.DictWriter(f,fieldnames=list(row));w.writeheader();w.writerows(meta.values())
 info=dict(tokenizer=h((base/'tokenizer.json').read_bytes()),template=h(l.chat_template.encode()),eos=l.eos_token_id,vocab=cfg['vocab_size'],max_input=max(map(len,inputs.values())),mtp_shapes=shapes,model=cfg['architectures'],draft=dc['architectures'],max_output=4096)
 wr('results/assets.json',info)
 print({k:v for k,v in info.items() if k!='mtp_shapes'})
 for g in ['speed8','speed32']:
  t=[len(v) for k,v in inputs.items() if g in k];print(g,len(t),min(t),max(t))
if __name__=='__main__':main()
