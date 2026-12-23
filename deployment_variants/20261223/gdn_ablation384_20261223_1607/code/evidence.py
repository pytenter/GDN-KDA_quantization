"""Export only digests and summary checks; excludes arguments bearing host or path."""
from verify384 import *
import re
os.chdir(R)
src=R/'release';src.mkdir(exist_ok=True)
comparisons=[];paths={};seals={}
for model in ['9B','4B']:
 w=R/model
 seals[model]=dict(code={p.name:sha(p)for p in sorted((w/'src').glob('*.py'))},deployment=sha(w/'checksums'),jobs=sha(R/'plan/jobs_384.csv'),execute=sha(w/'execute.sh'),plans={p.name:sha(p) for p in (w/'plans').glob('*.json')},mtp=read(w/'out/qual0/mtp_check.json'))
 for i in [0,1]:
  qr=w/'out'/('qual'+str(i)); fr=w/'out'/('formal'+str(i))
  def ties(p):
   x=read(p/'check384.json')['threshold']
   return sum(1 for g,m,a,k in x if a==.4 and k!=m)
  g=read(qr/'captures.json')
  check=dict(model=model,gpu=i,qual_graphs=g['count'],qual_decisions=g['decisions'],synthetic_tie_cases=28,tie_errors_old=None,tie_errors_final=ties(qr))
  if model=='9B' and (R/'ops/v0/9B/out'/qr.name).exists():
   before=R/'ops/v0/9B/out'/qr.name
   check['tie_errors_old']=ties(before)
   check['short_outputs_matched_after_fix']=sum((read(f)['ids']==read(qr/'requests'/f.name)['ids'])for f in (before/'requests').glob('*.json'))
   check['short_actions_matched_after_fix']=sum([[r['k'],r['actions']]for r in read(before/'rounds'/f.name)]==[[r['k'],r['actions']]for r in read(qr/'rounds'/f.name)]for f in (before/'requests').glob('*.json'))
   wr(src/('precheck9B_'+str(i)+'.json'),read(before/'check384.json'))
  if (fr/'captures.json').exists():
   a=read(fr/'captures.json')
   check.update(formal_graphs=a['count'],formal_decisions=a['decisions'],mtp_match=(read(qr/'mtp_check.json')==read(fr/'mtp_check.json')))
   assert a['count']+136==g['count'] and a['decisions']==g['decisions'] and check['mtp_match']
  comparisons.append(check)
wr(src/'source_digests.json',seals);wr(src/'boundary_checks.json',comparisons)
events=[]
for p in (R/'ops').glob('*-formal*.log'):
 log=p.read_bytes().decode(errors='replace')
 events.append(dict(log_id=p.name,hash=sha(p),completed=len(re.findall('EARLY_ONLINE ',log)),model_loads=log.count('Q4_MTP_MATCHED 15'),tracebacks=log.count('Traceback (most recent call last)'),late_compile_warnings=log.count('to compile after serving started'),lm_widths=sorted(set(map(int,re.findall('P0_CAPTURE verify lm ([0-9]+)',log)))),optional_import_warnings=log.count("No module named 'numba'")))
wr(src/'log_checks.json',events)
print('qualification graph counts',[(x['qual_graphs'],x.get('formal_graphs'),x['tie_errors_old'],x['tie_errors_final'])for x in comparisons])
if (R/'ops/runtime.sha256').is_file():
 fp=read(Path(os.environ['PRE'])/'fingerprint4.json')
 path=Path(os.environ['V'])/'runtime/python/sglang'
 s={line.split()[1]:line.split()[0]for line in (R/'ops/runtime.sha256').read_text().splitlines()}
 runtime={x:sha(path/x)for x in sorted(set(s)|set(fp['runtime']))}
 for files in (s,fp['runtime']):assert all(runtime[k]==h for k,h in files.items())
 wr(src/'runtime.json',runtime)
