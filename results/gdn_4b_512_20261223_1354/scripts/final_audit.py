"""Audit completion, count observed waits without attributing GPU time twice, flag sensitive contrasts."""
from windows import read,save,root
import collections,json,hashlib
from datetime import datetime,timezone
T=root/'tables';D=root/'data'/'4B'
deploy=root.parents[1]/'deployment_variants'/'20261223'/root.name
for ix,base in [('plan/remote.sha256',D),(deploy/'ops/audit_revision.sha256',deploy)]:
 for s in (root/ix).read_text().splitlines():
  sha,file=s.split(None,1)
  assert hashlib.sha256((base/file).read_bytes()).hexdigest()==sha,file
fin=json.loads((D/'final_status.json').read_text())
assert fin['done'] and not fin['errors']
assert all([fin[f'card{i}'][k] for k in ('formal','pre','post','qual','remaining')]==[256,6,6,22,0]for i in [0,1])
req=list(read(D/'requests.csv'));eq=list(read(D/'equivalence.csv'))
assert len(req)==736 and len(eq)==704
assert all(x['eager_fallback']=='0'and x['rounds']==x['graph_rounds'] and all(x[k]=='True'for k in ('length_equal','ids_equal','stop_equal','sha_equal'))for x in eq)
assert sum(int(x['rounds'])for x in eq)==json.loads((T/'4B/independent.json').read_text())['rounds']
sums=[];overhead=[]
for g in '01':
 a=[x for x in req if x['gpu']==g]
 q=[x for x in eq if x['device']==g]
 counts=collections.Counter(x['key']for x in a)
 assert len(counts)==16 and set(counts.values())=={23}
 assert {x['key'] for x in q}==set(counts) and len(q)==352
 for k in range(1,16):
  fx=[r for r in q if r['method']=='fixed'+str(k)]
  assert len(fx)==16 and all(r['widths']==str(k+1) and int(r['graph_draft_steps'])==int(r['rounds'])*(k-1)for r in fx)
 sums.append(dict(gpu=g,questions=len(counts),historical=len([r for r in a if not r['job_id']]),new=sum(r['stage']=='formal' for r in a),total=len(a),equal=len(q),checked_graph_rounds=sum(int(x['rounds']) for x in q),fallback=0,drift_only=12))
save(T/'coverage.csv',sums)
for group in ('all','8K','32K'):
 for method,alias in [('linear11','M1'),('svip-tuned','SVIP'),('dv','Draft & Verify'),('specpp','SpecDec++'),('v3','Utility-V3'),('svip-h','S-fast'),('linearM211','M2')]:
  r=[x for x in req if (x['method']==method or (method=='svip-h' and x['method'].startswith(method))) and group in ('all',x['context'])]
  assert len(r)==(32 if group=='all'else 16)
  def tot(k):return sum(int(z[k]) for z in r)
  n=tot('rounds')
  overhead.append(dict(method=alias,scope=group,requests=len(r),emitting_rounds=n,non_emitting=tot('non_emitting'),reads=tot('reads'),read_wait_ms_per_round=tot('sync_ns')/n/1e6,wait_us_per_read=tot('sync_ns')/tot('reads')/1000,host_apply_us_per_round=tot('switch_ns')/n/1000 if all(z['switch_ns'] for z in r)else '',ms_per_round=sum(float(z['decode_seconds'])for z in r)*1e3/n))
save(T/'controller.csv',overhead)
sensitive=[r for r in read(T/'effects.csv')if r['drift_alert']=='1']
save(T/'sensitive.csv',sensitive)
# No GPU work is issued. A new all-depth out-of-fold selection needs all 15 k for each contributing question.
items=collections.defaultdict(set)
for x in sensitive:
 for r in req:
  g='GPU'+r['gpu'];s=x['scope'];b=r['context'];e=r['entropy']
  if s not in ('all',e,b,e+'_'+b,g,g+'_'+b):continue
  m=x['reference']
  if r['method']=='linear11' or (m=='CV15' and r['method'].startswith('fixed')) or r['method']=={'M2':'linearM211','Utility-V3':'v3'}.get(m,m.replace('Fixed-','fixed')):
   items[r['gpu'],r['key'],r['method']].add('/'.join(x[k]for k in ('cap','scope','reference','metric')))
if items:save(T/'retest.csv',[dict(gpu=g,key=k,method=m,flagged_contrasts='|'.join(sorted(v)),status='not_scheduled')for (g,k,m),v in sorted(items.items())])
print('Final balanced panel',sums,'sensitive comparisons',len(sensitive))
