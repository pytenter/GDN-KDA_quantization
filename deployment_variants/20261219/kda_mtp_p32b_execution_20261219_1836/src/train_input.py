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
 meta={x['key']:x for x in csv.DictReader(open('frozen/previous_train.csv'))}
 selected=rd('private/previous_train.json')
 assert set(selected)==set(meta) and len(meta)==128
 inputs={};norm=set();seen=set()
 for key,row in meta.items():
  x=selected[key];ids=x['input_ids']
  assert dig(ids)==row['input_sha256']
  s=q.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)
  assert s.startswith(a) and s.endswith(b),(key,len(a),len(b))
  raw=s[len(a):len(s)-len(b)]
  if h(raw.encode())!=row['text_sha256']:
   # Qwen trims user input on both sides. Recover only exact whitespace by the historical SHA.
   ws=['','\n','\n\n',' ','  ',' \n','\r\n','\n ','\t','\n\n\n','\n\n\n\n','    ','\n    ','\n\n    ']
   match=next((a+raw+b for a in ws for b in ws if h((a+raw+b).encode())==row['text_sha256']),None)
   if match is None:
    for form in ['NFC','NFD','NFKC','NFKD','raw']:
     u=raw if form=='raw' else unicodedata.normalize(form,raw)
     more=list(dict.fromkeys(ws+[z*i+v for z in [' ','\n','\t','\r\n'] for i in range(1,33) for v in ['','\n',' ']]))
     for pre in more:
      hh=hashlib.sha256((pre+u).encode())
      for post in more:
       z=hh.copy();z.update(post.encode())
       if z.hexdigest()==row['text_sha256']: match=pre+u+post;break
      if match is not None:break
     if match is not None:break
   if match is None: print('unresolved',key,flush=True);continue
   raw=match
  assert h(raw.encode())==row['text_sha256']==row['text_sha256'] and q(render(q,raw),add_special_tokens=False).input_ids==ids,key
  norm.add(h(' '.join(unicodedata.normalize('NFKC',raw).split()).encode()))
  text=render(l,raw);ids=l(text,add_special_tokens=False).input_ids
  inputs[key]=ids;row.update(ling_tokens=len(ids),ling_sha256=dig(ids),rendered_sha256=h(text.encode()))
  seen.add(dig(ids))
 assert len(norm)==len(seen)==128

 dev=list(csv.DictReader(open('results/inputs.csv')))
 for field in ('prompt_id','text_sha256','ling_sha256'):
  assert not {r[field] for r in dev}&{r[field] for r in meta.values()}
 assert all(r['role']=='train' for r in meta.values())
 assert max(map(len,inputs.values()))+192+96 < rd('results/assets.json')['max_input']+4192
 wr('private/extra.json',inputs)
 with open('results/extra_inputs.csv','w') as f:
  w=csv.DictWriter(f,fieldnames=list(row));w.writeheader();w.writerows(meta.values())
 print('ready',len(inputs),min(map(len,inputs.values())),max(map(len,inputs.values())))
if __name__=='__main__':main()
