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
from panel import rows,save,put,schedule
def recover(q,a,b,row,ids,key):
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
   if match is None: raise ValueError('raw SHA mismatch '+key)
   raw=match
  assert h(raw.encode())==row['text_sha256']==row['text_sha256'] and q(render(q,raw),add_special_tokens=False).input_ids==ids,key
  return raw
def main():
 q=tok(os.environ['P2_REF_TOKENIZER']);l=tok(os.environ['P2_TARGET'])
 a,b=render(q,'P2_EXAMPLE_TEXT').split('P2_EXAMPLE_TEXT')
 info=rd('fixed/assets.json')
 assert h((Path(os.environ['P2_TARGET'])/'tokenizer.json').read_bytes())==info['tokenizer']
 assert h(l.chat_template.encode())==info['template'] and l.eos_token_id==info['eos']==156895
 dev=rows('fixed/main.csv');tr=rows('fixed/extra_inputs.csv')
 historical={r['key']:r for r in rows('fixed/inputs.csv')}
 valid={};train={};seen=set();norm=set();missing=[];meta=[]
 for role,table,doc,dst in [('train',tr,os.environ['TRAIN_Q'],train),('dev',dev,os.environ['EVAL_Q'],valid)]:
  seq=rd(doc)
  for r in table:
   k=r['key']
   try:
    ids=seq[k]['input_ids']
    assert dig(ids)==r.get('qwen_sha256',r.get('input_sha256'))
    raw=recover(q,a,b,r,ids,k)
   except (ValueError,KeyError,AssertionError) as e:
    if role!='dev' or k in historical:raise
    missing.append(k);continue
   txt=render(l,raw);ids=l(txt,add_special_tokens=False).input_ids
   n=h(' '.join(unicodedata.normalize('NFKC',raw).split()).encode());z=dig(ids)
   assert n not in norm and z not in seen,k
   seen.add(z);norm.add(n)
   new=dict(ling_tokens=str(len(ids)),ling_sha256=z,rendered_sha256=h(txt.encode()))
   if role=='train' or k in historical:
    old=r if role=='train' else historical[k]
    assert all(v==old[name] for name,v in new.items()),k
   dst[k]=ids
   if role=='dev':meta.append(dict(r,**new,norm_sha=n))
   if len(dst)%16==0:print(role,len(dst),flush=True)
 assert len(train)==128 and set(historical)<=set(valid)
 if missing:
  meta=[r for r in meta if r['key'] in historical]; valid={k:valid[k] for k in historical}
 assert len(meta)==len(valid) in (32,128)
 info['max_input']=max(map(len,list(train.values())+list(valid.values())))
 wr('private/extra.json',train);wr('private/inputs.json',valid)
 save('results/inputs.csv',meta);save('results/panel.csv',schedule(meta))
 put('results/assets.json',info)
 put('results/isolation.json',dict(dev=len(valid),prior=32,added=len(valid)-32,unresolved=missing,train=128,
      prior_hash_matches=32,train_hash_matches=128,normalized_unique=len(norm),ling_unique=len(seen),
      max_input=info['max_input'],lengths={g:[min(u),max(u)] for g in ('speed8','speed32') for u in [[int(r['ling_tokens']) for r in meta if r['group']==g]]}))
 assert set(rd('private/inputs.json'))==set(valid)
 print('INPUTS OK',rd('results/isolation.json'))
if __name__=='__main__':main()
