"""Recheck pipeline identity, raw-sourced stats and selected branch. Whitelist public outputs."""
import json,os,csv,sys,hashlib,shutil
from pathlib import Path
R=Path(__file__).resolve().parents[1];os.chdir(R)
sys.path.insert(0,str(R/'GDN_P1_P2_4090'))
import pipeline as p
from replicate import cross
def rd(q):return json.loads(Path(q).read_bytes())
def sha(q):return hashlib.sha256(Path(q).read_bytes()).hexdigest()
assert Path('ops/exit_code').read_text().strip()=='0'
status=rd('status.json');gate=rd('decision.json')
assert status['state']=='DONE' and status['selected']==gate['selected']
assert gate['stats_sha256']==sha('P1/stats.json') and gate==dict(**p.decide(rd('P1/stats.json')),stats_sha256=gate['stats_sha256'])
f=rd('frozen.json')
assert f['run_id']==R.name and f['adapter']==sha('code/adapter.py') and f['protocol']==sha('manifest.private.json')
jobs,refs=p.preflight(R/'repo')
phases=['P1','P2'] if gate['run_p2'] else ['P1']
if not gate['run_p2']:
 assert not (R/'P2').exists()
 h=p.historical_m1(R/'repo',refs)
 assert h==rd('historical_M1.json')
 cross(list(csv.DictReader(open(R/'repo'/p.ROOT/'receipts_384.csv',encoding='utf-8-sig'))),'OLD',h)
report={}
for ph in phases:
 d=R/ph
 for k,v in rd(d/'COMPLETE.json').items():assert sha(d/k)==v
 audit=rd(d/'audit.json')
 assert all(audit[k]is True for k in p.AUDIT_KEYS)
 rr=p.read_receipts(d,ph,jobs[ph],refs,f['protocol'])
 stats=p.analyse(ph,rr)
 assert stats==rd(d/'stats.json')
 assert cross(rr,ph,stats)==rd(d/'independent.json')
 report[ph]=dict(n=len(rr),rounds=audit['rounds'],unique=len({x['job_id']for x in rr}),tokens=sum(int(x['output_tokens'])for x in rr))
p.put(R/'review.json',report)
dst=R/'sanitized';dst.mkdir(exist_ok=True)
def copy(path):
 t=dst/path
 t.parent.mkdir(exist_ok=True,parents=True)
 shutil.copy2(R/path,t)
for n in ['status.json','decision.json','review.json','frozen.json','ops/gpu.csv','ops/timeline','ops/exit_code','ops/adapter_files.json','ops/outer.sha256']+([] if gate['run_p2'] else ['historical_M1.json']):copy(Path(n))
for ph in phases:
 for n in ('gpu0.csv','gpu1.csv','rounds.csv.gz','packets.csv.gz','COMPLETE.json','execution.csv','audit.json','environment.json','stats.json','independent.json'):copy(Path(ph)/n)
 for n in ('.gate','_qualification.csv','_switch_checks.csv'):copy(Path('checks')/(ph+n))
 for m in p.MODELS:
  for i in '01':
   d=R/'deploy'/ph/m/'out'/('qual'+i)
   p.put(dst/ph/f'qual_{m}_{i}.json',{n:rd(d/(n+'.json'))for n in ['p12_checks','eager-graph','switches','captures','numeric']})
for i in ['0','1','None']:copy(Path('ops')/('adapter'+i+'.jsonl')) if (R/'ops'/('adapter'+i+'.jsonl')).exists()else None
manifest=rd('manifest.private.json')
p.put(dst/'configuration.json',dict(base=manifest['base'],run_id=manifest['run_id'],models=manifest['models'],hardware=manifest['env'],protocol=sha('manifest.private.json'),rules=manifest['phase_order'],devices='0,1; original UUID match checked privately',bindings={k:v for k,v in manifest['files'].items() if k.startswith(('code/','repo/','GDN_P1_P2_4090/')) or '/src/' in k or k.endswith('/checksums')}))
(dst/'CHECKSUMS.sha256').write_text(''.join(sha(q)+'  '+str(q.relative_to(dst))+'\n'for q in sorted(dst.rglob('*'))if q.is_file()and q.name!='CHECKSUMS.sha256'))
print(report,flush=True)
if (R/'code/report12.py').exists():
 import report12
 report12.make(dst,R/'repo')
