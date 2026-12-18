from plan_selection import *
from audit import audit,atomic
import collections
w=B/sys.argv[1]
info=[]
for name,t in read(w/'tasks.json').items():
 j=w/'out'/name
 check=read(j/'checked.json')
 ticket=read(w/(name+'.rc.json'))
 assert ticket['code']==0 and ticket['protocol']==hashfile(w/'frozen.sha256')
 manifest=read(j/'manifest.json')
 assert manifest['gpu_uuid']==ticket['card'][0]
 assert check['protocol']==ticket['protocol']
 assert len(set(tuple(x)for x in manifest['executions']))==len(manifest['executions'])==check['requests']
 if t['phase']=='hi':assert not check['source_diff'],check['source_diff']
 p=read(j/'physical.json')
 h=collections.Counter()
 for q in (j/'requests').glob('*.json'):
  z=read(q)
  for k,n in z.get('graph_histogram',{}).items():h[k]=max(h[k],n)
 info.append(dict(check=check,exit=0,elapsed=ticket['end']-ticket['start'],memory_mib=check['peak'],mode=t['phase'],gpu=manifest['gpu'],versions={k:manifest[k] for k in ['torch','cuda','sglang','triton','ring','seed','controller']},physical={k:p[k]for k in ('snapshot','shared_mtp_weights','state_kv_dtype','periodic_replay','buffers')},graphs=dict(h),manifest_sha=hashfile(j/'manifest.json'),hashes={f.name:hashfile(f)for f in sorted(j.glob('*.json'))}))
assert len({read(w/'out'/name/'manifest.json')['gpu_uuid']for name in read(w/'tasks.json')})==2
atomic(A/'checked_jobs.json',info)
for f in ['PAPERS.md','analysis.py','verify_public.py']:shutil.copyfile(N/f,A/f)
atomic(A/'calibration.json',read(w/'fit.json'))
rec=read(w/'new-test.json')['archived_manifest']
atomic(A/'run_manifest.json',dict(id=N.name,model='Qwen/Qwen3.5-9B',model_hash=hashfile(w/'new-test.json'),model_manifest_hash=hashlib.sha256(json.dumps(rec['model'],sort_keys=True).encode()).hexdigest(),data_revision=read(w/'new-test.json')['revision'],candidate_status='development',tp=1,batch=1,protocol=hashfile(w/'frozen.sha256'),base='8231a1e',paths={f.name:hashfile(f)for f in sorted((w/'src').glob('*.py'))},scripts={f.name:hashfile(f)for f in sorted(N.glob('*.py'))},input_hashes=read(w/'folds.json')))
