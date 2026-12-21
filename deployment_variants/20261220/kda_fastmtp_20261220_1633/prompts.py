"""Private train split only. Never export prompts or IDs to the publication tree."""
import csv,json,os,re,random,unicodedata,hashlib,collections
from pathlib import Path
import pyarrow.parquet as pq
from capture import prompt_rows,digest_ids
from transformers import AutoTokenizer
from runner import put,read,ids
from ling_head import sha
source=Path('private/source/train.parquet')
revision='fdf72ae0827c1cda404aff25b6603abec9e3399b'
assert sha(source)=='bbfadf5ed1278ba2208c837fdcad865adf65f5df55d80abadab2745db13fcb5e'
tok=AutoTokenizer.from_pretrained(os.environ['P2_TARGET'],local_files_only=True,trust_remote_code=True)
excl=set()
for r in csv.DictReader(open('fixed/inputs.csv')):
 excl.update([r[k] for k in r if 'sha' in k])
def norm(t):return re.sub(r'\W','',unicodedata.normalize('NFKC',t).casefold())
def grams(t,n=5):return {t[i:i+n] for i in range(len(t)+1-n)}
def normid(t):return hashlib.sha256(norm(t).encode()).hexdigest()
exposure=set()
for t in read('private/inputs.json').values():
 assert digest_ids(t) in excl
 exposure.update(grams(norm(tok.decode(t)),12))
def classify(x):
 t=x['text']
 if len(t)>=800:return 'extended'
 if x['lang']=='zh':return 'zh'
 if re.search(r'\b(python|java|html|sql|c\+\+|script|program|coding|code|function|linux|css|javascript|bash|regex|programming|php|api)\b',t,re.I):return 'code'
 if re.search(r'\b(math\w*|calculat\w+|equation|integers?|probability|solve|derivative|arithmetic|multiply|theorem|number\w*|statistics|algebra|triangle|proof|formula|percent\w*)\b|\d+\s*[-+/*^=]\s*\d',t,re.I):return 'math'
 return 'en'
cols=['message_tree_id','message_id','lang','text','parent_id','role','deleted','synthetic']
tab=pq.read_table(source,columns=cols,filters=[('role','=','prompter'),('lang','in',['en','zh'])])
root=[x for x in tab.to_pylist() if x['parent_id'] is None and not x['deleted'] and not x['synthetic'] and 20<=len(x['text'])<=10000 and not re.search(r'speed.bench|livecodebench|gpqa|aime ?26|mmlu|gsm8k|<\|',x['text'],re.I)]
rng=random.Random(446);rng.shuffle(root)
selected=[];finger=[];trees=set();skipped=collections.Counter();limits=dict(extended=24,zh=121,code=110,math=92,en=370)
seen=collections.Counter()
for x in sorted(root,key=lambda x:-len(x['text']) if classify(x)=='extended' else 0):
 group=classify(x)
 if seen[group]>=limits[group]:continue
 t=norm(x['text']);g=grams(t);g12=grams(t,12)
 if x['message_tree_id'] in trees or len(g)<10 or (g12 and len(g12&exposure)>.28*len(g12)) or any(len(g&f)>=.57*min(len(f),len(g)) for f in finger):
  skipped['near_or_source']+=1;continue
 _,key,tt=next(prompt_rows([dict(split='train',text=x['text'])],excl,tok))
 if len(tt)>3584:skipped['length']+=1;continue
 selected.append(dict(id=key,tree=x['message_tree_id'],topic=group,text=x['text'],input_ids=tt))
 trees.add(x['message_tree_id']);finger.append(g);seen[group]+=1
rng.shuffle(selected)
for i,x in enumerate(selected):x.update(split='dev' if i%8==0 else 'train')
assert len(selected)>=620,len(selected)
assert len(list(prompt_rows(selected,excl,tok)))==len(selected)
put('private/queue.json',selected)
with open('private/prompts.jsonl','x') as f:
 for x in selected: print(json.dumps({k:x[k] for k in ['text','split']},ensure_ascii=False),file=f)
info=dict(source='OpenAssistant/oasst1',revision=revision,sha=sha(source),license='Apache-2.0',split='train',use='root human prompts only',seed=446,queue=len(selected),topic=seen,skipped=skipped,range_tokens=[min(len(r['input_ids']) for r in selected),max(len(r['input_ids']) for r in selected)],prompts_sha=sha(Path('private/prompts.jsonl')))
print(info);put('results/data.json',info)
