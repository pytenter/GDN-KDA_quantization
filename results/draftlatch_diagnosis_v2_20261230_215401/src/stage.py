"""Run on the existing private machine from a new working directory."""
import os,sys,shutil,hashlib,json,csv,subprocess,socket,collections
from pathlib import Path as P
from patch_v2 import patch
root=P.cwd();old=P(os.environ['PREV_RUN']); src=P(__file__).parent
read=lambda f:json.loads(f.read_bytes())
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
def save(f,x):f.parent.mkdir(parents=True,exist_ok=True);f.write_text(json.dumps(x,indent=1,sort_keys=True)+'\n')
def nvs(col):return subprocess.check_output(['nvidia-smi','--query-gpu='+col,'--format=csv,noheader'],text=True).strip().splitlines()
assert not (root/'seal.json').exists()
site=read(old/'site.json');assert site['devices']==nvs('uuid') and sha(old/'site.json')==read(old/'identity.json')['site']
assert nvs('name')==['NVIDIA GeForce RTX 4090 D']*2
assert sha(src/'panel.csv')=='fcc3bad152b2445393481a3ccc1b4a5c30a5f8b54d7b863cd920814e54b06a59'
panel=list(csv.DictReader((src/'panel.csv').open()));assert len(panel)==12
def cname(p):return p['unit']+('-t'+p['turn'] if p['cap']=='1024' else '')
def arms(i,p,r):
 a=['dl40','svip-tuned','stepwise'];b=['extraB','extraC','extraD']
 if not r:return a+b*int(p['rep4way'])
 h=(i+r-1)%3; a=a[h:]+a[:h];b=b[h:]+b[:h]
 if not int(p['rep4way']):return a
 return [z for pair in zip(a,b)for z in (pair if (r+i)%2 else pair[::-1])]
assert sha(old/'private/messages.jsonl')==site['messages']
(root/'private').mkdir();(root/'logs').mkdir()
texts={x['unit']:x for x in map(json.loads,(old/'private/messages.jsonl').read_text().splitlines())}
(root/'private/messages.jsonl').write_text(''.join(json.dumps(texts[p['unit']])+'\n'for p in panel if p['dataset']=='MT' and p['turn']=='1'))
seal={'devices':site['devices'],'code':{},'stages':{},'jobs':{},'source':sha(old/'identity.json'),'panel':sha(src/'panel.csv'),'files':{}}
for i,m in enumerate(['9B','4B']):
 w=root/'deploy'/m;o=old/'deploy'/m;orig=sha(o/'src/online3.py')
 assert orig==['772dbd058ef5d1359daf631521348616c7c921a4d016347bc83ce6db7f1ed3bf','fa6ec4b5c0e9748872f42714f0975db414f8fdb649eb246976ea71b86eb746ce'][i]
 assert sha(o/'engine.sha256')==site['models'][m]['engine']
 subprocess.run(['sha256sum','--quiet','-c','engine.sha256'],cwd=o,check=True)
 shutil.copytree(o/'src',w/'src',ignore=shutil.ignore_patterns('*.pyc','__pycache__'))
 shutil.copyfile(src/'v2probe.py',w/'src/v2probe.py')
 patch(w/'src/online3.py')
 for f in ['frozen.json','selected.pt','folds.json','warm.json']:shutil.copyfile(o/f,w/f)
 origplans=[next(iter(read(p).values())) for p in sorted((o/'plans').glob('01_dev-*-AR.json'))]
 pool={k:meta for t in origplans for k,meta in t['meta'].items()}
 keys=set(map(cname,panel)); origtest=read(o/'new-test.json')
 origtest['prompts']=[x for x in origtest['prompts'] if x['key'] in keys];assert len(origtest['prompts'])==12
 save(w/'new-test.json',origtest)
 bank=read(o/'input-tokens.json')
 warm={g:next(cname(x)for x in panel if x['dataset']==d)for g,d in [('speed8','8K'),('speed32','32K')]}
 save(w/'input-tokens.json',{k:bank[k]for k in keys if k in bank})
 stages=[];count=0
 for stage in ['first','short','long']:
  ps=[(i,x)for i,x in enumerate(panel)if ('first' if x['unit']=='GSM-412' else 'short' if x['cap']=='1024' else 'long')==stage]
  for kind in ['AR','SD']:
   tag=stage+'-'+kind;cap=int(ps[0][1]['cap'])
   jobs=[];meta={};route={}
   for r in [0,1,2,3]:
    for j,p in ps:
     key=cname(p)
     base=pool[key+':ar:0']
     assert base['phase']=='01_dev' and base['unit']==p['unit'] and int(base['cap'])==cap and int(base['turn'])==int(p['turn'])
     for a in (['ar'] if kind=='AR' else arms(j,p,r)):
      jobs.append([key,a,r]);count+=1;ctrl=a in ('dl40','extraB','extraC','extraD','stepwise')
      typ=('stepwise' if a=='stepwise' else 'single104')if ctrl else a
      if ctrl:route[a]=[typ,'0.40']
      meta[key+':'+a+':'+str(r)]={**base,'job_id':m+'-v2-'+str(count),'gpu':str(i),'phase':'v2','arm':a,'actual_arm':typ,'rep':str(r),'tau':'0.40' if ctrl else '','sequence':str(count),'ref_ar':key+':ar:0','mt_history':p['unit']+'-t1:ar:0' if int(p['turn'])==2 else ''}
   plan=dict(device=i,band='speed8',mode='test',rep=0,keys=[cname(p)for _,p in ps],jobs=jobs,methods=list(dict.fromkeys(a for k,a,r in jobs)),meta=meta,warm=warm,route=route,fold=m+'_'+str(i))
   save(w/'plans'/(tag+'.json'),{tag:plan});stages.append([tag,stage+'-AR','ar'if kind=='AR' else 'm1formal',str(cap),len(jobs)])
 assert count==252
 for folder in ['triton','nv']:
  source=old/'cache'/str(i)/m/folder
  if source.exists():shutil.copytree(source,root/'cache'/str(i)/m/folder)
 (w/'engine.sha256').write_text(''.join(sha(p)+'  '+str(p.relative_to(w))+'\n'for p in sorted(w.rglob('*')) if p.is_file()))
 seal['code'][m]=[orig,sha(w/'src/online3.py'),sha(w/'engine.sha256')];seal['stages'][m]=stages
 print('verified',m,stages,flush=True)
seal['files']={f.name:sha(f)for f in src.iterdir()if f.is_file()}
save(root/'seal.json',seal)
