"""The only new inputs here are qualification prompts."""
import json,csv,array,hashlib
def hs(ids):return hashlib.sha256(array.array('I',ids)).hexdigest()
def formal_bank(R,old,tok,m):
 def load(p):return json.loads(p.read_bytes())
 from prepare import band
 msgs={x['unit']:x['user_messages'] for x in map(json.loads,(R/'private/messages.jsonl').read_text().splitlines())}
 short=load(R/'queue.json')['scope']=='short'
 assert len(msgs)==(320 if short else 0)
 expected=load(R/'private/first_tokens.json')
 speed=load(R/'private/inputs.json')
 tokens={};cases=[];folds={}
 def add(key,ids,turn=1,unit='',fold=-1):
  assert key not in folds
  if turn==1:
   assert ids and len(ids)+4112<=40750
   tokens[key]=dict(input_ids=ids,input_sha256=hs(ids))
  folds[key]=fold
  cases.append(dict(key=key,turn=turn,unit=unit,group=band(key),role='test',input_sha256=hs(ids) if ids else 'pending'))
 def encode(s):
  text=tok.apply_chat_template([dict(role='user',content=s)],add_generation_prompt=True,enable_thinking=False,tokenize=False)
  return tok.encode(text,add_special_tokens=False)
 bank=load(old/'input-tokens.json')
 with (R/'selection.csv').open()as f:
  for r in csv.DictReader(f):
   k=r['unit']
   if r['dataset'] in ('8K','32K'):
    ids=speed[k]['input_ids']
    assert len(ids)==int(r['length']) and hs(ids)==r['fingerprint'] and r['stratum'] in ('Q1','Q2','Q3','Q4')
    add(k,ids,1,k,r['fold'])
   else:
    assert len(msgs[k])==(2 if r['dataset']=='MT' else 1)
    add(k+'-t1',encode(msgs[k][0]),1,k,r['fold'])
    assert tokens[k+'-t1']['input_sha256']==expected[k],('template drift',k)
    if len(msgs[k])==2:add(k+'-t2',[],2,k,r['fold'])
 assert len(folds)==(384 if short else 64) and len(tokens)==(320 if short else 64)
 warm=load(old/'plans/formal0.json')['formal0']['warm']
 assert set(warm)=={'speed8','speed32'} and set(warm.values()).isdisjoint(folds)
 for key in warm.values():
  z=bank[key]
  assert hs(z['input_ids']) not in {v['input_sha256']for v in tokens.values()}
  tokens[key]=dict(input_ids=z['input_ids'],input_sha256=hs(z['input_ids']))
 checks={'qzero':'Respond with just the letter Z.','qchain':'List the integers from 1 to 175, separated by a space. Include all integers.','qmix':'Describe how the different seasons affect wild birds, in a short paragraph.','q32':'Write a short recipe for making tea.'}
 for k,s in checks.items():add(k,encode(s))
 used={v['input_sha256'] for k,v in tokens.items() if k not in warm.values()}
 for g in ('speed8','speed32'):
  key='qual-'+g+'-dev'
  choices=sorted(z for z in bank if '-'+g+'-' in z and z not in warm.values() and 6500<=len(bank[z]['input_ids'])<=36638)
  ids=bank[choices[0] if choices else warm[g]]['input_ids']
  assert hs(ids) not in used
  add(key,ids);checks[key]=None
 return tokens,cases,folds,warm,list(checks)
