"""Independent public checks. Every compared artifact is derived from paired, redacted evidence."""
import sys,os,json,csv,gzip,math,hashlib,statistics,collections
from pathlib import Path
p=Path(os.environ.get('RESULTS','.'))
def rows(x):return list(csv.DictReader((p/x).open()))
def read(x):return json.loads((p/x).read_bytes())
def same(a,b):assert math.isclose(float(a),float(b),rel_tol=1e-9,abs_tol=1e-9),(a,b)
def group(xs,fields):
 d=collections.defaultdict(list)
 for x in xs:d[tuple(x[k] for k in fields.split())].append(x)
 return d
def micro():
 w=read('winner.json');d=rows('micro_raw.csv')
 assert len({(r['key'],r['turn']) for r in d if r['stage'] in ('fit','check')})==32
 assert len({r['key'] for r in d if r['stage']=='fit'})==4
 assert len({r['key'] for r in d if r['stage']=='check'})==12
 by=group([r for r in d if r['stage'] in ('fit','check') and r['k']=='3'],'stage key turn kind')
 assert len(by)==64
 scores=collections.defaultdict(dict)
 for (stage,key,turn,kind),v in by.items():
  assert len(v)==84 and len({r['N'] for r in v})==1
  for i in range(1,22):
   vs=[r for r in v if int(r['rep'])==i]
   assert {r['order'] for r in vs}==set('0123')
  for s in ['0','8','16','32']:
   field='wall_ns' if kind=='wall' else 'extend_ms'
   times={(r['rep'],r['s']):float(r[field]) for r in v}
   if stage=='fit':
    scores[s].setdefault(kind,[]).append(statistics.median(times[str(i),s]/times[str(i),'0'] for i in range(1,22)))
 for s,x in scores.items():
  same(statistics.geometric_mean(x['event']),w['ratio'][s]['extend']);same(statistics.geometric_mean(x['wall']),w['ratio'][s]['wall'])
 best=min(t['extend'] for t in w['ratio'].values())
 assert w['decision']==min((q['wall'],int(s)) for s,q in w['ratio'].items() if q['extend']<=best*1.01)[1]
 for r in rows('micro_checks.csv'):
  assert int(r['identical_target'])==1 and float(r['independent_rel'])<1e-4
  assert int(r['physical'])==int(r['k'])+1 and (not r['lse_abs'] or float(r['lse_abs'])<=read('protocol.json')['limits']['lse_abs'])
 return len(d)
def check():
 m=micro();n=rows('natural.csv');jobs=rows('online.csv')
 assert len(set(x['job_id'] for x in n))==len(n)==len(jobs)==512
 assert len(set(x['signature'] for x in n))==1
 meta={r['key']:r for r in rows('inputs.csv')}
 assert len(meta)==32
 for key in meta:
  v=[x for x in n if x['key']==key]
  assert len(v)==16 and len(set((x['n'],x['output_sha'],x['end']) for x in v))==1
  assert all(x['input_sha']==meta[key]['ling_sha256'] for x in v)
 split=read('winner.json')['new']
 with gzip.open(p/'natural_rounds.jsonl.gz','rt') as f:
  for a,b in zip(jobs,n):
   assert all(a[k]==b[k] for k in a),a
   assert int(b['decode_n'])+int(b['first_n'])==int(b['n'])<=4096
   assert int(b['ttft_ns'])+int(b['decode_ns'])==int(b['total_ns'])
   z=json.loads(next(f));assert z['job']==b['job_id']
   if b['arm']=='A1':assert int(b['rounds'])==int(b['n'])-1==z['AR_regular_steps'];continue
   r=z['sequence'];u=1
   for x in r:
    assert x['k']==int(b['k']) and x['w']==x['ext_w']==x['k']+1
    assert 0<x['N']<=x['L']+1==x['logical']<=x['w'] and x['before']==u
    assert x['ext_split']==(split if b['route']=='new' else 0) and x['extend']==x['fold']==1
    u+=x['N']
   assert u==int(b['n']) and len(r)==int(b['rounds']) and sum(x['L'] for x in r)==int(b['L'])
  assert not f.readline()
 for x in rows('T4_natural.csv'):
  v=[r for r in n if r['arm']==x['arm'] and x['rep'] in ('both',r['repeat']) and x['length'] in ('all',r['cell'],r['cell'].split('-')[0])]
  s=lambda l:sum(int(r[l]) for r in v if l not in ('decode_n','decode_ns') or int(r['measurable']))
  same(s('decode_n')*1e9/s('decode_ns'),x['tok_s']);same(s('n')*1e9/s('total_ns'),x['e2e'])
 assert len(rows('rebuild.csv'))==32
 branches=rows('all_branches.csv');strict=rows('strict_branches.csv')
 assert [r for r in branches if r['strict']=='1']==strict
 for key,v in group(branches,'key anchor').items():
  assert len(v)==len(set((r['k'],r['repeat']) for r in v))==45
  assert all(int(r['aligned']) and int(r['wall_ns'])>0 for r in v)
  assert all(int(r['strict'])==(int(r['remaining'])>16 and not int(r['clipped'])) for r in v)
 assert len(rows('labels.csv'))==len(rows('features.csv'))==len(branches)//3
 for a in rows('T5_cost.csv'):
  v=[x for x in strict if x['k']==a['k'] and x[a['anchors']]=='1' and x['cell'].startswith(a['length']+'-')]
  same(sum(int(x['N']) for x in v)*1e9/sum(int(x['wall_ns']) for x in v),a['tok_s'])
 jobs=rows('extra_plan.csv')
 if jobs:
  assert len(jobs)==len(rows('extra_natural.csv')) and len(jobs) in (96,192)
 return dict(micro=m,primary=512,starts=len(branches)//45,wall=len(branches),eligible=len(strict),labels=len(rows('labels.csv')),extra=len(jobs))
if __name__=='__main__':print(json.dumps(check(),sort_keys=True))
