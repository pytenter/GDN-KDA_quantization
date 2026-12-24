"""Read only, private server. Emit aggregate counts and code checksums only."""
from pathlib import Path
import json, csv, collections,hashlib,sys,os
R=Path.cwd()
def read(f):return json.loads(f.read_bytes())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
jobs=list(csv.DictReader((R/'jobs.csv').open()))
pr=read(R/'protocol.json')
result={}
for model in ['9B','4B']:
 base=R/'deploy'/model
 if len(sys.argv)>1 and model not in sys.argv[1:]:continue
 cfg=read(base/'frozen.json')
 assert cfg['live']['speed8']['linearTau11']['p12_tau']==.4
 assert cfg['bounds']['speed8']['svip-h16']==1.6 and cfg['bounds']['speed8']['svip-tuned']==.8623298687114018
 assert sha(base/'selected.pt')==pr['models'][model]['spec']['sha256']
 result[model]={'src':{name:sha(base/'src'/name) for name in 'online3.py paired_deep.py live.py predict3.py paper.py v3_segments.py runner.py'.split()}}
 for dev in ['0','1']:
  refs={}; check=collections.Counter()
  for typ in ('AR','SD'):
   tag='run'+typ+dev
   ar=typ=='AR'
   root=base/'out'/tag
   plan=[x for x in jobs if x['model']==model and x['gpu']==dev and x['stage']==typ]
   assert read(root/'manifest.json')['gpu_uuid']==pr['devices'][int(dev)]
   assert read(root/'complete.json')['requests']==len(plan)
   warm=list((root/'rounds').glob('*warm*.json'))
   assert ar or len(warm)==15
   graph=None
   for job in plan:
    name=job['unit']+'-t'+job['turn']
    arm=job['method']
    fn='early:speed8:'+name+':'+arm+':0.json'
    r=read(root/'requests'/fn)
    check['requests']+=1
    assert r['assignment']==job and r['first_tokens']==1
    assert refs.setdefault(name,(r['ids'],r['input_sha256'],r['finish']))==(r['ids'],r['input_sha256'],r['finish'])
    assert r['decode_tokens']==r['output_tokens']-1 and r['packets'][0][0]==1 and r['packets'][-1][0]==len(r['ids'])
    assert r['end']>=r['packets'][-1][1] and r['packets'][0][1]+r['decode_seconds']==r['end']
    h=r['graph_histogram'];assert set(h)=={'EXTEND/1/0','DECODE/1/1'}
    effective=r['decode_tokens'] if ar else r['rounds']
    if graph is None:
     # AR warm-up packets were not saved. Exclude first AR request from delta checks.
     if not ar:graph={'EXTEND/1/0':len(warm),'DECODE/1/1':sum(1+len(read(x)) for x in warm)}
     else:check['ar_first_unattributed']+=1
    if graph is not None:
     assert h['EXTEND/1/0']-graph['EXTEND/1/0']==1
     extra=h['DECODE/1/1']-graph['DECODE/1/1']-effective
     check[typ+'_deltas']+=1
     check[typ+'_extra_'+str(extra)]+=1
    graph=h
    if ar:continue
    assert r['rounds']==r['verify_count'] and r['non_emitting_rounds']==0
    rs=read(root/'rounds'/fn);q=1
    for row in rs:
     assert row['before']==q and row['after']>q and row['after']<=q+row['accepted']+1
     assert not row.get('audit') and not set(row)&{'gpu_interval_ms','timeline','events','argmax','logit_top2','candidates','switch_checks','spec_audit'}
     q=row['after']
     k=row['k'];ms=row['decisions'];a=row['actions'];counts=row['bursts']
     assert row['graph'] and row['verify_width']==k+1 and row['draft_graph_steps']==sum(counts)==k-1
     if arm.startswith('fixed'):
      assert k==int(arm[5:]) and not a and not ms and row['sync_ns']==0 and counts==[k-1]
      check['native_rounds']+=1
     else:
      assert ms and a[-1]==k and len(a)==len(ms)
      assert ms[0]==(2 if arm=='specpp' else 1) and all(x<0 and m-x==n for x,m,n in zip(a,ms,ms[1:]))
      assert counts==[j-i for i,j in zip([1]+ms,ms+[k]) if j>i]
      assert row['sync_ns']>0
      if arm=='linearTau11':
       assert k==ms[-1]+1 and ms==list(range(1,k))
       check['tau40_one_extra']+=int(row['p12_extend'])
      if arm=='dv':
       check['dv_feedback_reads']+=row.get('feedback_read',0)
       if row['before']==1:assert row['smooth'] is None and row['gamma']==.6
      check['dynamic_rounds']+=1
      check[arm+'_rounds']+=1
    assert q==r['output_tokens']
  assert len(refs)==96//2
  result[model][dev]=dict(check)
print(json.dumps(result,indent=2))
