"""Construct the second MT turn once from this card's AR, outside measured time."""
import os,json,hashlib,array
from pathlib import Path
def hs(ids):return hashlib.sha256(array.array('I',ids)).hexdigest()
class Turn:
 def __init__(self,tokens,out,task):
  self.w=Path(os.environ['ABL_PANEL'])
  self.path=out.parent/os.environ['CROSS_AR']
  self.tokens=tokens
  self.tok=None
  self.log=out/'bound'
  self.log.mkdir(exist_ok=True)
 def prepare(self,c):
  if self.tok is None:
   from transformers import AutoTokenizer
   self.tok=AutoTokenizer.from_pretrained(os.environ['M'],local_files_only=True)
   self.bank={x['unit']:x['user_messages'] for x in map(json.loads,(self.w.parent.parent/'private/messages.jsonl').read_text().splitlines())}
  item=c['unit']; ref=json.loads((self.path/'requests'/('early:speed8:'+item+'-t1:ar:0.json')).read_bytes())
  assert ref['method']=='ar' and ref['protocol_sha']==os.environ['P12_DIGEST'] and ref['output_sha256']==hs(ref['ids'])
  x,y=self.bank[item];ans=self.tok.decode(ref['ids'],skip_special_tokens=True,clean_up_tokenization_spaces=False)
  conv=[dict(role='user',content=x),dict(role='assistant',content=ans),dict(role='user',content=y)]
  text=self.tok.apply_chat_template(conv,tokenize=False,enable_thinking=False,add_generation_prompt=True)
  ids=self.tok.encode(text,add_special_tokens=False)
  assert x.strip() in text and y.strip() in text and ans.strip() in text
  c.update(input_sha256=hs(ids),history_sha256=ref['output_sha256'])
  record=dict(input_ids=ids,input_sha256=hs(ids),history_sha256=c['history_sha256'])
  p=self.log/(c['key']+'.json')
  if p.exists():assert json.loads(p.read_bytes())==record
  else:
   p.with_suffix('.tmp').write_text(json.dumps(record));p.with_suffix('.tmp').replace(p)
  self.tokens[c['key']]=record

