"""Independent recomputation using TSV/CSV and SHA-pinned GPU receipts."""
import json,hashlib,math,csv,itertools,collections,statistics,sys,array
from pathlib import Path
from verify_ledger import verify
M=Path(__file__).resolve().parent;root=M.parents[2];Y=root/'results'/M.name;X=root/'run'/M.name
table=lambda n:list(csv.DictReader(open(Y/(n+'.csv'))))
def check(a,b):assert math.isclose(float(a),float(b),rel_tol=1e-9,abs_tol=1e-9),(a,b)
def groups(rows,*names):
 t=collections.defaultdict(list)
 for r in rows:t[tuple(r[n]for n in names)].append(r)
 return t
def natural(p,where,stage):
 original=verify(where,stage)
 for r in table(p+'_natural'):
  q=original['throughput'][r['group']+'_'+r['m']]
  for k,h in [('N','n'),('T','s'),('tps','tps')]:check(r[k],q[h])
 ps=groups(table(p+'_prompts'),'group','b')
 for r in table(p+'_pairs'):
  data=ps[r['group'],r['b']]
  a=sum((float(t['ra'])-float(t['rb']))*(float(t['wa'])+float(t['wb']))/2 for t in data)
  b=sum((float(t['ra'])+float(t['rb']))*(float(t['wa'])-float(t['wb']))/2 for t in data)
  check(r['within'],a);check(r['wt'],b);check(a+b,r['diff'])
 return original['items']
def fork(p,phase):
 raw=table(p+'_raw')
 seen=groups(raw,'group','source','key','generated','rep','m');assert len(seen)==len(raw)
 n=0
 for f in (X/'out').glob(phase+'-*/cross/*.json'):
  b=json.load(open(f))
  for r in b['rows']:
   t,=seen[b['group'],b['source'],b['key'],str(b['generated']),str(r['repeat']),r['method']]
   assert t['prefix']==b['prefix'] and t['state']==b['state']
   check(r['wall_ns']*1e-9,t['t']);check(r['k'],t['k']);check(r['n'],t['raw_n'])
   val=r['output']
   for i,c in enumerate(val):
    if c in (248044,248046):val=val[:i+1];break
   check(len(val),t['n']);assert hashlib.sha256(array.array('I',val).tobytes()).hexdigest()==t['out_sha']
   n+=1
 check(len(raw),n)
 source=groups(raw,'group','m');val={}
 for x in table(p+'_matrix'):
  rows=source[x['group'],x['m']]
  need=[r for r in rows if x['source']=='all' or r['source']==x['source']]
  by=groups([r for r in need if r['common']=='True'],'key')
  def re(field):return sum(statistics.mean(map(lambda r:float(r[field]),items)) for items in by.values())
  a,b=re('n'),re('t')
  check(x['weighted_n'],a);check(x['weighted_seconds'],b);check(x['tps'],a/b)
  check(x['raw_tps'],sum(int(t['n'])for t in need)/sum(float(t['t'])for t in need))
  val[x['group'],x['source'],x['m']]=a/b
 for x in table(p+'_pairs_fork'):
  a,b=(val[x['group'],x['source'],x[t]]for t in ['a','b'])
  check(a/b,x['ratio']);check(a-b,x['diff'])
 for (g,a,b),rows in groups(table(p+'_diagonal'),'group','a','b').items():
  t={x['part']:float(x['tps'])for x in rows}
  check(t['controller']+t['trajectory'],val[g,a,a]-val[g,b,b])
  check(t['diagonal'],val[g,a,a]-val[g,b,b])
 return n
def budget():
 block=table('P2_budget');index=groups(table('P1_raw'),'key','source','rep','m')
 for key,g in groups(block,'key','source','rep','m','scope').items():
  assert len(g)==5 and len(set(x['K'] for x in g))==1
  if key[-1]!='all':continue
  t=index[key[:-1]];k=sum(int(x['k']) for x in t);check(k,g[0]['K'])
  know=[r for r in g if r['mode']=='known'][0];given=[r for r in g if r['mode']=='online'][0]
  for field in ['n','t']:
   check(sum(float(x[field])for x in t),given[field])
   fixed=[next(y for y in index[key[:3]+('fixed'+x['k'],)] if y['plan']==x['plan']) for x in t];check(sum(float(x[field])for x in fixed),know[field])
 joined=groups(block,'group','m','scope','mode')
 for rec in table('P2_allocation'):
  rows=joined[tuple(rec[k]for k in ('group','m','scope','mode'))]
  check(rec['drafts'],sum(int(r['K'])for r in rows));check(rec['tps'],sum(float(r['n']) for r in rows)/sum(float(r['t'])for r in rows))
 for r in table('P2_delta'):
  v=[x for x in table('P2_time_raw') if x['group']==r['group'] and x['m']==r['m'] and x['exact']=='True']
  a,b=[statistics.mean([float(x['ms']) for x in v if x['mode']==q]) for q in [r['a'],r['b']]];check(a-b,r['per_round_ms'])
 return len(block)
def gp():
 d=table('P4_cases')
 assert len(d)==len(groups(d,'key','m'))==192
 for r in table('P4_quality'):
  v=[x for x in d if x['m']==r['m']];check(len(v),32)
  check(r['correct'],sum(int(x['correct'])for x in v))
  check(r['invalid'],sum(int(x['invalid'])for x in v))
  for x in v:
   ref=json.load(open(X/'private/graded'/x['key']/(x['m']+'.json')))
   assert ref['output']==x['h'] and int(ref['gold']==ref['predicted'])==int(x['correct'])
 return len(d)
def main():
 ok={}
 ok['old']=natural('P0',X.parent/'gdn_mtp_v3_gpu_pilot_20261216/out','natural')
 if (Y/'P1_matrix.csv').exists():ok['primary']=fork('P1','main')
 if (Y/'P2_delta.csv').exists():ok['allocation']=budget()
 if (Y/'P3_natural.csv').exists():ok['hi']=natural('P3',X/'out','hi')
 if (Y/'P3_matrix.csv').exists():ok['pilot_branches']=fork('P3','highref')
 if (Y/'P4_cases.csv').exists():ok['gpqa']=gp()
 print(ok)
 (Y/'recheck.json').write_text(json.dumps(ok))
if __name__=='__main__':main()
