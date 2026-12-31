"""Run from any directory. Requires only the Python standard library. Does not launch inference."""
import sys,subprocess,tempfile,json,hashlib,gzip,csv
from pathlib import Path as P
tools=P(__file__).resolve().parent;base=tools.parent;raw=base/'raw'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
for line in (base/'SHA256SUMS').read_text().splitlines():
 hex,path=line.split('  ',1)
 assert not P(path).is_absolute()and '..'not in P(path).parts and sha(base/path)==hex,path
print('SHA256SUMS: OK',flush=True)
att=json.load((raw/'attestation.json').open())
assert att['complete']and att['measured']==378 and att['total']==504
assert att['extra_process_samples']==0
def rows(n):return list(csv.DictReader((raw/(n+'.csv')).open()))
st=rows('stages');req=rows('requests')
assert len(st)==len({(r['model'],r['stage']) for r in st})==12
expected=json.load((base/'ACCEPTANCE.json').open())
for i,m in enumerate(('9B','4B')):
 subset=[r for r in req if r['model']==m]
 assert len(subset)==252 and all(int(r['gpu'])==i and r['ar_equal']=='1'for r in subset)
 assert sum(r['arm']=='AR'for r in subset)==48 and sum(r['rep']=='0'for r in subset)==63
 assert sum(int(r['rounds'])for r in subset)==sum(int(r['verifies'])for r in subset)==[45836,36416][i]
 assert max(int(r['used_MiB'])for r in rows('telemetry')if r['model']==m)==expected['peak_sampled_MiB'][i]
 assert sum(int(r['entropy_ok'])for r in st if r['model']==m)==[2126,1160][i]
 for r in [v for v in st if v['model']==m]:
  assert r['uuid_match']==r['protocol_match']=='1'
  assert int(r['requests'])==int(r['timed'])+int(r['probed'])==sum(x['stage']==r['stage']for x in subset)
print('Receipt counts, stage, binding, stop and graph checks: OK')
# Preserve the original driver attestation and independently bind the published variants.
source_list=base/'ORIGINAL.sha256'
assert sha(source_list)=='dfd330fcf5b460d86e67900aeab1b09e62a320ef2b4d7f08d9a115fd3574d678'
saved={r[66:]:r[:64] for r in source_list.read_text().splitlines()}
redacted=json.loads((base/'PUBLICATION.json').read_text())['public_edits']
assert len(saved)==121 and set(redacted)<=set(saved)
assert sha(raw/'attestation.json')==saved['raw/attestation.json']
for n,h in att['sources'].items():assert saved['src/'+n]==h,n
for name,h in saved.items():
 if name in redacted:
  assert redacted[name]['source_sha256']==h and redacted[name]['public_sha256']!=h,name
  h=redacted[name]['public_sha256']
 assert sha(base/name)==h,name
def run(script,*args):
 subprocess.run([sys.executable,'-B',str(tools/script),*map(str,args)],check=True)
def comp(p,ref):
 if p.suffix=='.gz':assert gzip.open(p).read()==gzip.open(ref).read(),p.name
 elif p.suffix=='.csv':
  a=list(csv.reader(p.open()));b=list(csv.reader(ref.open()))
  assert len(a)==len(b)and a[0]==b[0],p.name
  for k,(x,y)in enumerate(zip(a,b)):
   assert len(x)==len(y)
   for u,v in zip(x,y):
    if u!=v:assert abs(float(u)-float(v))<1e-8*max(abs(float(v)),1.),(p,k,u,v)
 else:assert sha(p)==sha(ref),p.name
with tempfile.TemporaryDirectory()as t:
 d=P(t);out=d/'stats'
 run('ar_recompute.py',base);run('derive.py',base,d/'history_checks')
 for f in (d/'history_checks').iterdir():comp(f,base/'history_checks'/f.name)
 run('fairness.py',base,d)
 for k in ['equal_savings.csv','budget_totals.csv']:comp(d/k,base/k)
 for f in ('stats.py','timeline.py','opportunity.py'):run(f,raw,out)
 run('sensitivity.py',base,out)
 assert {f.name for f in out.iterdir()}=={f.name for f in (base/'stats').iterdir()}
 for f in out.iterdir():comp(f,base/'stats'/f.name)
 run('tables.py',out,d/'MEASUREMENTS.zh.md');comp(d/'MEASUREMENTS.zh.md',base/'MEASUREMENTS.zh.md')
 run('figure.py',out,d/'timeline.svg');comp(d/'timeline.svg',base/'timeline.svg')
 run('view.py',raw,d);comp(d/'timeline.html',base/'timeline.html')
if (base/'components/proof.json').exists():
 proof=json.load((base/'components/proof.json').open())
 assert proof['output_matches']and proof['chains_match']and proof['steps']==len(list(csv.DictReader((base/'components/components_us.csv').open())))
 assert proof['sha']==sha(base/'components/components_us.csv') and proof['patch']==sha(base/'components/component.diff')
proof=json.load((base/'ar_probe/proof.json').open())
assert proof['output_matches'] and proof['steps']==221 and proof['sha']==sha(base/'ar_probe/ar_meta.csv') and proof['patch']==sha(base/'ar_probe/component.diff')
print('Verified archived summaries, timing statistics and CPU/GPU traces.')
