from common import *
import re
U=X.parent/'gdn_mtp_v3_component_ablation_20261216'
sys.path.insert(0,str(U/'deps'))
import pyarrow.parquet as pq
from tokenizers import Tokenizer
from jinja2.sandbox import ImmutableSandboxedEnvironment
meta=X.parent/'gdn_query_state_reader_20261213T0556Z/model-meta'
templ=read(meta/'tokenizer_config.json')['chat_template']
env=ImmutableSandboxedEnvironment(trim_blocks=True,lstrip_blocks=True)
def fail(e):raise ValueError(e)
env.globals['raise_exception']=fail
render=env.from_string(templ);tok=Tokenizer.from_file(str(meta/'tokenizer.json'))
def encode(msg):
 s=render.render(messages=[dict(role='user',content=msg)],add_generation_prompt=True,enable_thinking=False)
 return tok.encode(s,add_special_tokens=False).ids
inv=list(csv.DictReader((R/'inventory.csv').open()));prior=read(U/'gpu/panel/exclude.json')
oldplan=read(R/'panel/new-test.json');orig=read(R/'panel/input-tokens.json')
assert oldplan['revision']=='fa4e669bee2a4393c56aa8ed05a7c667897f9590'
assert sha(templ.encode())==read(Z/'unseen.json')['template'] and sha((meta/'tokenizer.json').read_bytes())==read(Z/'unseen.json')['tokenizer']
by={(x['group'],x['question_id']):x for x in inv}
exposed=set(prior['ids']+prior['texts']+prior['tokens'])
for x in oldplan['prompts']:exposed.update([x['prompt_id'],x['input_sha256'],x['text_sha256']])
for t in (X.parent/'gdn_mtp_utility_v3/inputs').glob('speed*.json'):
 for x in read(t).get('warm',[]):exposed.add(digest(x['input_ids']))
sigs={};texts={};schema={}
for g,src in zip(groups,['gdn_replay_motivation_20261211','gdn_draft_budget_ablation_20261206']):
 file=X.parent/src/'inputs'/f'throughput_{g[5:]}k.parquet'
 assert sha(file.read_bytes())==read(X.parent/'gdn_mtp_utility_v3/panel/inventory.json')[g]['parquet_sha']
 table=pq.read_table(file);schema[g]=table.column_names
 for a in table.to_pylist():
  q=a['question_id'];x=by[g,q];s=a['turns'][0];assert x['text_sha256']==sha(s.encode())
  norm=re.sub(r'\s+',' ',s.strip())
  sigs[g,q]={sha(norm[k:k+512].encode())for k in [1000,len(norm)//3,len(norm)//2,len(norm)*2//3,len(norm)-1000]};texts[g,q]=s
used=set();used_sig=[]
def tokens(x):return {x[j] for j in ['question_id','input_sha256','text_sha256','source_id'] if x[j]}
for x in inv:
 if x['prior']=='True' or tokens(x)&exposed:
  used.update(tokens(x));used_sig.append(sigs[x['group'],x['question_id']])
keep={g:[] for g in groups}
for x in sorted(inv,key=lambda r:(r['category']!='low_entropy',tag(r['question_id']))):
 if x['ok']!='True' or x['in_band']!='True' or x['category'] not in ['high_entropy','low_entropy']:continue
 g=x['group'];q=x['question_id'];sig=sigs[g,q]
 if tokens(x)&used or any(len(sig&z)>=3 for z in used_sig) or not x['source_id']:continue
 used.update(tokens(x));used_sig.append(sig)
 if x['category']=='high_entropy':keep[g].append(x)
old=oldplan['prompts'];toks=orig.copy();allp=[];private=[];avail={}
for g in groups:
 pool=keep[g];avail[g]=dict(previous=sum(x['ok']=='True' and x['category']=='high_entropy' and x['in_band']=='True' and x['group']==g for x in inv),current=len(pool))
 assert len(pool)>=32
 assert len(set(x['task'] for x in pool))==1
 pool.sort(key=lambda x:(int(x['n']),tag(x['question_id'])))
 choices=[]
 for st,part in enumerate(np.array_split(pool,4)):
  for x in sorted(part,key=lambda x:tag('high'+x['question_id']))[:8]:choices.append((st,x))
 frozen=set(x['question_id'] for st,x in choices)
 private.extend(x for x in pool if x['question_id'] not in frozen)
 for j,(st,x) in enumerate(choices):
  i=g[-1];q=x['question_id'];k=f'he-{g}-{j:02d}';t=encode(texts[g,q]);assert digest(t)==x['input_sha256'] and len(t)==int(x['n'])
  allp.append(dict(group=g,key=k,prompt_id=q,source_id=x['source_id'],stratum=st,task=x['task'],input_sha256=digest(t),text_sha256=x['text_sha256'],prompt_tokens=len(t),device=j%2,j=j,role='test'))
  toks[k]=dict(input_ids=t,input_sha256=digest(t))
store(X/'private/untouched.json',private)
store(Y/'partition.json',dict(revision=oldplan['revision'],counts=avail,holdout=sha((X/'private/untouched.json').read_bytes()),schema=schema,seed=446,selection='task x length quartile, 8 per quartile, global duplicate/source/near screen',excluded_hash=sha((U/'gpu/panel/exclude.json').read_bytes()),tokenizer=sha((meta/'tokenizer.json').read_bytes()),template=sha(templ.encode())))
print(avail,schema)
# Draw only previously exposed GPQA IDs, stratified by unmodified prompt length.
arch=X/'private/gdn-gpqa.json';assert sha(arch.read_bytes())=='24f8bb04537083fd2c9f49b0925611bcfc1dcd16a2f68c347b6ea0ca5d0132e3'
seen={(x['case'],x['input_sha256'])for x in csv.DictReader((X.parent/'table1_gpqa_lcb_s1_20261208/merged/cases.csv').open())if x['model']=='gdn'}
gp=[];eligible=[x for x in read(arch)['cases'] if (x['id'],x['prompt_sha']) in seen];assert len(eligible)>=32
for st,part in enumerate(np.array_split(sorted(eligible,key=lambda x:(len(x['ids']),x['id'])),4)):
 for row in sorted(part,key=lambda x:tag('quality'+x['id']))[:8]:
  a,b='<|im_start|>user\n','<|im_end|>\n<|im_start|>assistant\n<think>\n'
  s=row['prompt'];assert s.startswith(a) and s.endswith(b) and tok.encode(s,add_special_tokens=False).ids==row['ids']
  assert sha(array('q',row['ids']).tobytes())==row['prompt_sha']
  msg=s[len(a):-len(b)];t=encode(msg);k=row['id'];j=len(gp)
  gp.append(dict(group='speed8',key=k,prompt_id=row['question_id'],task='gpqa',stratum=st,input_sha256=digest(t),text_sha256=sha(msg.encode()),prompt_tokens=len(t),device=j%2,j=j,role='test'))
  toks[k]=dict(input_ids=t,input_sha256=digest(t))
for name,P in [('old',old),('high',allp),('gp',gp)]:
 for v in P:
  assert v['prompt_tokens']+4096+16<=40750 and digest(toks[v['key']]['input_ids'])==v['input_sha256']
 ds=X/name;store(ds/'new-test.json',dict(oldplan,prompts=P,revision=oldplan['revision'] if name!='gp' else '83022cefff930aea54f654c0b282e74b9eeda5c6'))
 store(ds/'input-tokens.json',{x['key']:toks[x['key']]for x in P})
 save('panel_'+name,({k:x[k] for k in ('group','key','prompt_id','input_sha256','text_sha256','prompt_tokens','device','task','source_id','stratum') if k in x}for x in P))
 print(name,len(P),min(x['prompt_tokens'] for x in P),max(x['prompt_tokens'] for x in P))
