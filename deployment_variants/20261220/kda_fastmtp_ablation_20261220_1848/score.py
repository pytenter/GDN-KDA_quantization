"""Independent verification on the private host. Only a blinded four-field key + L and hash leave it."""
from pathlib import Path
from collections import Counter,defaultdict
import json,hashlib,csv,array,sys,os,struct
from safetensors import safe_open
def read(path):return json.loads(Path(path).read_bytes())
def rows(p):return list(csv.DictReader(open(p)))
def digest(x):return hashlib.sha256(x).hexdigest()
def filehash(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def tokhash(x):
 assert sys.byteorder=='little'
 return digest(struct.pack('<%dI'%len(x),*x))
def emit(p,x):
 p=Path('results')/p
 tmp=p.with_suffix('.part');tmp.write_text(json.dumps(x,sort_keys=True,indent=2,allow_nan=False));tmp.replace(p)
def table(p,data):
 p=Path('results')/p
 tmp=p.with_suffix('.part')
 with open(tmp,'w') as fp:
  w=csv.DictWriter(fp,list(data[0]));w.writeheader();w.writerows(data)
 tmp.replace(p)
def main():
 import panel
 official,orig=panel.original(Path('fixed'))
 base=read('results/tensor_hashes.json');inputs=read('private/inputs.json')
 target=read('raw/AR/complete.json')['files']
 assert set(target)==set(inputs) and len(inputs)==32
 expect_names=sorted(read(Path(os.environ['SOURCE_RUN']).parent/'kda_draft_quality_20261220_1429/ops/A-v1/sidecar.json')['translated'])
 results=[];audit={};early=[];loaded={};gpu=set();env=[];chains=defaultdict(list)
 from rank_native import get_models
 mods,actual_gpu=get_models(Path("private/train/to_native.json"))
 arms=[m['tag'] for m in mods]
 old={panel.ident(r):(int(r['L15']),r['candidate_sha']) for r in rows(Path(os.environ['FZ'])/'results/native_scores.csv') if r['arm']=='R4'}
 assert set(old)==set(official)
 for q in arms:
  root=Path('raw')/q
  seal=read(root/'complete.json')
  assert len(seal['files'])==seal['n']==(32 if q=='A' else 31)
  by_key={};count=Counter()
  for key,sha in seal['files'].items():
   p=root/(key+'.json')
   assert filehash(p)==sha==read(p.with_suffix('.sha'))
   doc=read(p);ar=Path('raw/AR')/(key+'.json')
   assert doc['q']==q and filehash(ar)==target[key]
   y=read(ar)['ids']
   assert doc['ids']==y and tokhash(y)==doc['output_sha'] and doc['finish']==read(ar)['finish']
   assert tokhash(inputs[key])==doc['input_sha'] and len(inputs[key])==doc['input_len']
   op=Path('ops')/doc['attempt'];by_key[key]=op
   if str(op) not in loaded:
    side=read(op/'sidecar.json');observed=read(op/'loaded.json')
    assert side['q']==q and not side['not_seen'] and len(side['raw'])==403 and sorted(side['translated'])==expect_names and len(expect_names)==18
    assert observed['same_embed'] and observed['same_head']
    assert side['raw']=={n:v[2] for n,v in base[q].items()}
    state=read(op/'state.json');manifest=read(op/'manifest.json')
    assert state['fold_on_commit'] and state['cache_len']==32 and manifest['splits']==16 and manifest['sglang'].startswith('0.5.19')
    graph=read(op/'graphs.json')
    assert len(graph['states'])==15 and graph['splits']==16
    gpu.add(manifest['uuid']);loaded[str(op)]=q
    env.append({**{k:manifest[k] for k in ('torch','sglang','cuda','triton','uuid','gpu','python','numeric','splits')},'arm':q,'loaded':len(side['raw']),'translated':expect_names,'state':state,'kernel_source_sha':filehash(op/'source.sha')})
   starts={};cursor=1
   for r in doc['trace']['rounds']:
    assert cursor==r['before'] and r['fold']==1 and r['ext_split']==16 and r['w']==r['rows']==r['k']+1
    assert r['N']==min(r['L']+1,len(y)-cursor)
    starts[cursor]=r;cursor+=r['N']
   assert cursor==len(y)
   count['outputs_A1_equal']+=1
   for iden in sorted(i for i in official if i[0]==key):
    _,a,prefix=iden
    assert a in starts and prefix==tokhash(inputs[key]+y[:a])
    ok=read(op/(f'{key}-{a}.ok'));assert ok['restored']
    count['restores']+=1
    def check(k):
     p=op/(f'{key}-{a}-{k}')
     s=read(str(p)+'.seal');c=read(str(p)+'.check')
     assert s['prefix_sha']==c['prefix_sha']==prefix and s['bonus']==c['bonus']==y[a-1]
     assert s['q']==c['q']==q and s['context']==c['context']==len(inputs[key])+a-1
     assert s['k']==c['k']==k and len(s['ids'])==k
     assert s['sha']==tokhash(s['ids'])==c['proposal_sha']
     assert c['graph']['ext_split']==16 and c['graph']['fold']==1
     l=next((i for i,x in enumerate(s['ids']) if x!=y[a+i]),k)
     assert l==c['accepted'] and c['emitted']==c['target'][:l+1]==y[a:a+l+1]
     return l,s['sha'],s['ids']
    l,sha,chain=check(15)
    if q=='old_R4':assert (l,sha)==old[iden], (iden, l, sha, old[iden])
    if ok['full']:
     for k in [1,3,5]:
      sl,ss,sc=check(k)
      early.append(dict(arm=q,key=key,anchor=a,k=k,accepted=sl,equals_k15_prefix=int(sc==chain[:k]),L_equal=int(sl==min(l,k))))
    results.append(dict(key=key,anchor=a,prefix_sha=prefix,arm=q,L15=l,candidate_sha=sha))
  audit[q]=dict(count)
 assert len(gpu)==1 and len(results)==738
 table('native_scores.csv',results);table('short_chain.csv',early)
 emit('audit.json',dict(coverage=audit,early_n=len(early),early_exact=sum(x['equals_k15_prefix'] for x in early),early_accepted_same=sum(x['L_equal'] for x in early),environment=env))
 assert len(early)==279
 assert next(iter(gpu)).removeprefix("GPU-")==actual_gpu[4:]
 bands={i:r['cell'].split('-')[0] for i,r in official.items()}
 data=[]
 for q in arms:
  for b,n in (('8K',127),('32K',119)):
   v=[r['L15'] for r in results if r['arm']==q and bands[panel.ident(r)]==b]
   assert len(v)==n
   x=dict(tag=q,band=b,n=n,**{'L'+str(k):sum(min(k,z) for z in v)/n for k in (5,8,15)},**{'P'+str(k):sum(z>=k for z in v)/n for k in range(1,16)})
   if q=='old_R4':assert (round(x['L5'],3),round(x['L15'],3))==((2.756,3.087) if b=='8K' else (2.731,2.975))
   data.append(x)
 table('quality.csv',data)
 emit("quality_gate.json",dict(prior_R4_all_246=True,matched=738,early=len(early),uuid=actual_gpu))
if __name__=='__main__':main()
