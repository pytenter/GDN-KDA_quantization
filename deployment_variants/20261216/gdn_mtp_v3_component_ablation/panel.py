from base import *
sys.path.insert(0,str(u/'deps'))
import pyarrow.parquet as pq
from tokenizers import Tokenizer
from jinja2.sandbox import ImmutableSandboxedEnvironment
import hashlib,collections,shutil
def sha(x):return hashlib.sha256(x).hexdigest()
def toksha(ids):return sha(np.array(ids,'<u4').tobytes())
v=root/'run/gdn_mtp_utility_v3/panel'
prev=read(v/'excluded.json')
ids=set(prev['ids']);texts=set(prev['texts']);tokens=set(prev['tokens'])
plan=read(v/'new-test.json');oldpanel={x['prompt_id']:x for x in plan['prompts']}
for loc in [v/'new-test.json',root/'run/gdn_mtp_target_feedback_v4/panel/new-test.json',root/'run/gdn_mtp_hidden_probe_20261216/input/cases.json']:
 d=read(loc)
 for x in d if isinstance(d,list) else d['prompts']:
  ids.add(x['prompt_id']);tokens.add(x['input_sha256']);texts.add(x.get('text_sha256',''))
for x in read(inp/'prompts.json').values():ids.add(x['id']);tokens.add(x['sha'])
strict=np.load(inp/'strict.npz');ids.update(strict['prompt_id']);tokens.update(strict['input_hash'])
meta=root/'run/gdn_query_state_reader_20261213T0556Z/model-meta'
template=read(meta/'tokenizer_config.json')['chat_template']
env=ImmutableSandboxedEnvironment(trim_blocks=True,lstrip_blocks=True)
def throw(e):raise ValueError(e)
env.globals['raise_exception']=throw
render=env.from_string(template)
tok=Tokenizer.from_file(str(meta/'tokenizer.json'))
def enc(txt):
 r=render.render(messages=[dict(role='user',content=txt)],add_generation_prompt=True,enable_thinking=False)
 return tok.encode(r,add_special_tokens=False).ids
folder=u/'gpu'/'panel';folder.mkdir(parents=True,exist_ok=True)
js(folder/'exclude.json',dict(ids=sorted(ids),texts=sorted(texts),tokens=sorted(tokens)))
seal=read(v/'inventory.json');prompts=[];encoded={};info={}
for g,src0,lo,hi in [(g8,'gdn_replay_motivation_20261211',7168,10240),(g32,'gdn_draft_budget_ablation_20261206',30000,36590)]:
 file=root/'run'/src0/'inputs'/f'throughput_{g[5:]}k.parquet'
 assert sha(file.read_bytes())==seal[g]['parquet_sha']
 data0=[x for x in pq.read_table(file,columns=['turns','category','question_id']).to_pylist() if x['category']=='low_entropy' and len(x['turns'])==1]
 for d in [d for d in data0 if d['question_id'] in oldpanel][:3]:
  assert toksha(enc(d['turns'][0]))==oldpanel[d['question_id']]['input_sha256']
 counts=collections.Counter()
 for d in sorted(data0,key=lambda d:sha(('v3-comp-20261216:'+d['question_id']).encode())):
  id0=d['question_id'];txt=d['turns'][0];th=sha(txt.encode())
  if id0 in ids or th in texts:counts['prior']+=1;continue
  a=enc(txt);h=toksha(a)
  if h in tokens:counts['dup']+=1;continue
  if not lo<=len(a)<=hi:counts['outside']+=1;continue
  counts['eligible']+=1
  key=f'new-{g}-{counts["eligible"]:03d}';ids.add(id0);texts.add(th);tokens.add(h)
  prompts.append(dict(key=key,group=g,prompt_id=id0,prompt_tokens=len(a),input_sha256=h,text_sha256=th,role='test'))
  encoded[key]=dict(input_ids=a,input_sha256=h)
 info[g]=dict(counts);print(g,info[g],flush=True)
js(w/'independent_inventory.json',info)
js(folder/'input-tokens.json',encoded);js(folder/'new-test.json',dict(prompts=prompts,archived_manifest=plan['archived_manifest'],revision=plan['revision']))
js(folder/'tasks.json',{f'{i}-{r}':dict(device=i,rep=r,mode='test',keys=[p['key'] for g in GG for p in [v0 for v0 in prompts if v0['group']==g][i::2]]) for i in [0,1] for r in range(3)})
