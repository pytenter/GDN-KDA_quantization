"""Read-only verification of private GPU receipts. Export only allowlisted fields."""
import json,os,sys,hashlib,csv,platform,collections
from pathlib import Path
sys.path.insert(0,str(Path('src').resolve()))
from runner import read,put,h,ids,rows
from qa_collect import validate,longest
from execution import check
os.environ.setdefault('QSTORE',str(Path('/dev/shm')/Path.cwd().name))
out=Path('release');out.mkdir(exist_ok=True)
def sha(f):
 s=hashlib.sha256()
 with open(f,'rb') as t:
  for x in iter(lambda:t.read(1<<21),b''):s.update(x)
 return s.hexdigest()
def save(path,r):
 p=out/path;temp=p.with_suffix('.tmp')
 with temp.open('w',newline='') as f:
  w=csv.DictWriter(f,list(r[0]),lineterminator='\n')
  w.writeheader();w.writerows(r)
 temp.replace(p)
def proof(d,q):
 assert (d/'exit.rc').read_text().strip()=='0',(q,d)
 m=read(d/'manifest.json')
 assert m['gpu']=='NVIDIA GeForce RTX 4090'
 st={k:m[k] for k in ('gpu','uuid','torch','cuda','python')}
 st['hashes']={k:sha(d/k) for k in ['source.tgz','source.sha','manifest.json']}
 if q=='D':
  assert len(m['loaded'])==58 and m['attention']=='sdpa'
  st.update({k:m[k] for k in ('attention','rotary_dtype','transformers','arch','embedding','head','official','loaded','selector_excluded')})
  st['smoke']=read(d/'gates.json')
  return st
 st.update({k:m[k] for k in ('route','splits','block','sglang','triton','numeric')})
 argv=list(m['argv'])
 for k,f in [('--model-path','TARGET'),('--speculative-draft-model-path',q)]:
  if k in argv:argv[argv.index(k)+1]='+f+'
 st.update(argv=argv,state=read(d/'state.json'))
 runtime=read(d/'loaded.json')
 st['runtime_hash']=h(json.dumps({k:v['sha256'] for k,v in runtime['sources'].items()},sort_keys=True).encode())
 assert m['numeric']=='aligned' and st['state']['buffers']['temporal']['dtype']=='torch.float32'
 if q!='AR':
  assert runtime['same_embed'] and runtime['same_head']
  assert st['state']['fold_on_commit'] and m['splits']==16
  side=read(d/'sidecar.json')
  assert side['raw']=={k:v[2] for k,v in read('results/tensor_hashes.json')[q].items()} and len(side['raw'])==403
  assert len(side['translated'])==18 and 'model.decoder.mlp.experts.w13_weight' in side['translated'] and 'model.decoder.mlp.experts.w2_weight' in side['translated']
  st.update(translated=side['translated'],sidecar_loaded=len(side['raw']),translated_unique=len(side['translated']),sidecar_receipt=sha(d/'sidecar.json'))
  g=read(d/'graphs.json')
  assert len(g['grouped'])==90 and g['splits']==16
  st.update(graph_widths=sorted(int(k)+1 for k in g['states']),kda_captures=g['kda_captures'])
 return st
def run():
 panel=rows('fixed/panel.csv');inp=read('private/inputs.json')
 versions=read('results/heads.json')
 for n in versions:versions[n]['revision']=versions[n].get('revision',versions[n].get('hf_revision'))
 ref={(r['arm'],r['key']):r for r in rows('fixed/natural.csv') if r['repeat']=='1'}
 a1={};coverage=[];points=[];environments={};profile=[];cross=[]
 old={(p['key'],int(p['anchor'])):p for p in rows('fixed/labels.csv') if p['oct']==p['strict']=='1' and p['k']=='15'}
 assert len(old)==len(panel)==246 and len(inp)==32
 for q in ['AR','A','D','B','C']:
  root=Path('raw')/q
  files=read(root/'complete.json')['files']
  assert set(files)==set(inp)-({'v3-speed32-096'} if q not in ('AR','A') else set())
  for key,expected in sorted(files.items()):
   raw=root/(key+'.json')
   assert sha(raw)==read(raw.with_suffix('.sha'))==expected
   doc=read(raw);attempt=doc['attempt'];d=Path('ops')/attempt
   if attempt not in environments:environments[attempt]=proof(d,q)
   finger=h(json.dumps(environments[attempt],sort_keys=True).encode())
   selected=sorted((r for r in panel if r['key']==key),key=lambda v:int(v['anchor']))
   if q!='D':
    hist=ref['B03' if q=='A' else 'A1',key]
    check(doc,key,inp[key],q,selected,hist)
    if q=='AR':a1[key]=doc
   y=a1[key]['ids'];x=inp[key];end=a1[key]['finish']['type']
   coverage.append(dict(q=q,key=key,attempt=attempt,valid=len(selected),status='verified' if selected else 'no_strict_oct',input_sha=ids(x),n_in=len(x),n_out=len(y),a1_sha=ids(y),end=end,receipt=expected))
   if q=='AR':continue
   if q=='A' and selected:
    capture=read(d/(key+'.capture.json'))
    assert capture['sha256']==sha(Path(os.environ['QSTORE'])/attempt/(key+'.bf16'))
    profile.append(capture)
   if q=='D':
    cand={r['anchor']:r for r in doc['chains']}
    assert len(cand)==len(doc['chains'])==len(selected)
   for j,z in enumerate(selected):
    a=int(z['anchor']);ctx=len(x)+a-1
    assert int(z['context'])==ctx and z['prefix_sha']==ids(x+y[:a])
    seen=forced=alignment=0;draft_ms=lm_ms=crop_ms=prev=None
    if q=='D':
     s=cand[a];draft_ms,lm_ms,crop_ms=s['ms'];prev=s['prev']
     assert prev==(int(selected[j-1]['context']) if j and doc['incremental'] else 0)
     assert s['context']==ctx and s['candidate_sha']==ids(s['ids'])
     peak=doc['peak'];reserved=doc['reserved']
    else:
     name=f'{key}-{a}-15'
     s=read(d/(name+'.seal'));t=read(d/(name+'.check'))
     info=read(d/(f'{key}-{a}.ok'))
     alignment=info['align'];forced=info['forced_reject_for_alignment']
     peak=doc['trace']['peak'];reserved=doc['trace']['reserved'];draft_ms=t['gpu_ms']
     seen=1
     if j==0:
      for k in [1,3,5,15]:
       other=read(d/(f'{key}-{a}-{k}.seal'))
       ch=read(d/(f'{key}-{a}-{k}.check'))
       cross.append(dict(q=q,key=key,anchor=a,k=k,chain_sha=ids(other['ids']),shared_prefix=int(other['ids']==s['ids'][:k]),actual=ch['accepted'],fixed=longest(other['ids'],y[a:a+k]),kv_restore=info['full']))
    assert s['prefix_sha']==z['prefix_sha'] and len(s['ids'])==15 and all(0<=v<157184 for v in s['ids'])
    l=longest(s['ids'],y[a:a+15])
    if q=='A':assert old[key,a]['candidate_sha']==ids(s['ids']) and int(old[key,a]['L'])==l
    points.append(dict(q=q,key=key,anchor=a,context=ctx,prefix_sha=z['prefix_sha'],cell=z['cell'],sha=ids(s['ids']),L15=l,right_censored=int(l==15),gpu_verified=seen,alignment_steps=alignment,one_step_rejects=forced,prev_cached=prev,draft_ms=draft_ms,lm_ms=lm_ms,crop_ms=crop_ms,peak_bytes=peak,reserved_bytes=reserved,config_sha=finger,revision=versions[q]['revision'],head_sha=versions[q]['sha'],receipt=expected))
 assert len(points)==len(set((r['q'],r['prefix_sha']) for r in points))==984
 assert len({m['uuid'] for m in environments.values()})==1
 assert len(cross)==372 and all(r['actual']==r['fixed'] for r in cross)
 assert len(profile)==31
 save('chains.csv',points);save('coverage.csv',coverage);save('checks.csv',cross)
 put(out/'feature_capture.json',profile)
 put(out/'manifest.json',dict(heads=versions,base=read('fixed/manifest.json')['target'],environment=environments,protocol=read('fixed/manifest.json')['protocol'],target_manifest_sha=sha('fixed/weights.csv'),exposed_input_sha=sha('fixed/inputs.csv'),panel_sha=sha('fixed/panel.csv'),reference='5568401d3f48999aed9abccf35287e763782b391',ubtree='ac8e77187d63d4996e2994f2eaec4ba6acedf00a'))
 put(out/'tensor_hashes.json',read('results/tensor_hashes.json'))
 print('PASS',len(points),'chains',len(cross),'crosschecks',len(set(r['key'] for r in points)),'questions')
if __name__=='__main__':run()
