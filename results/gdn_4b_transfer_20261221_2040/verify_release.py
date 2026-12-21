"""Reconcile the delivered release or its independently rebuilt tables."""
import sys,hashlib,json,csv,math,statistics,gzip
from pathlib import Path
R=Path(__file__).resolve().parent
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def read(n):return json.loads((R/'data'/n).read_bytes())
def lines(n):
 p=R/'data'/n
 if n in ('screen_rounds.jsonl','confirm_rounds.jsonl'):
  with gzip.open(str(p)+'.gz','rt',encoding='utf-8') as src:return [json.loads(t)for t in src]
 return [json.loads(t)for t in p.read_text(encoding='utf-8').splitlines()]
for line in (R/'CHECKSUMS.sha256').read_text().splitlines():
 h,p=line.split('  ',1);assert digest(R/p)==h,p
if len(sys.argv)>1:
 out=Path(sys.argv[1])
 for file in [*R.glob('T*.csv'),R/'correctness.json',R/'metrics.json',R/'manifest.json']:
  assert digest(file)==digest(out/file.name),file.name
q=read('questions.json')
a=read('champions.json')
src=lines('screen.jsonl');dst=lines('confirm.jsonl')
assert len(src)==128 and len(dst)==64 and len(q)==16
for stage,rows in (('screen',src),('confirm',dst)):
 ids=set()
 for t in rows:
  i,key,m=t['gpu'],t['key'],t['method']
  assert (i,key,m) not in ids;ids.add((i,key,m))
  assert q[key]['panel']==stage
  ref,=[v for v in rows if v['key']==key and v['gpu']==i and v['method']=='ar']
  assert tuple(t[x]for x in ('finish','input_sha256','output_sha256','output_tokens'))==tuple(ref[x]for x in ('finish','input_sha256','output_sha256','output_tokens'))
for g,k in a.items():
 def logscore(j):
  x=[math.log(t['decode_tokens'])-math.log(t['decode_seconds']) for t in src if t['groupid']==g and t['method']=='fixed'+str(j)]
  assert len(x)==2;return sum(x)
 assert k==max(range(1,16),key=logscore)
for row in lines('screen_rounds.jsonl'):
 assert row['k']==int(row['method'][5:])==row['draft_graph_steps']+1==row['verify_width']-1
rates=[]
for i in range(2):
 for b in ['speed8','speed32']:
  def calc(is_fixed):
   s=[r for r in dst if r['gpu']==i and r['group']==b and r['method']==('fixed'+str(a[r['groupid']])if is_fixed else 'linearM211')]
   assert len(s)==4
   return sum(t['output_tokens']-t['first_tokens']for t in s)/sum(t['seconds']-t['ttft']for t in s)
  rates.append(calc(False)/calc(True))
r=100*(math.prod(rates)**.25-1)
assert abs(r-json.loads((R/'metrics.json').read_text())['combined']['M2_Fixed_decode_tps'])<1e-8
print('Verified 192 requests, native depths and M2 / fixed change %.3f%%'%r)
