from adapt import *
import random,platform
O=OLD_RUN
def link(p,v):
 p=Path(p).resolve(strict=True);v=Path(v)
 if not v.exists():v.symlink_to(p)
 assert v.samefile(p)
def freeze():
 assert sha(O/'public/manifest.json')=='7c4ffe2bdf73608d6527d21ff0f524a9e6709deb365b90dd786637e7510a64e1'
 assert read(O/'public/verification.json')['model']==read(O/'frozen/ready.json')['model']==sha(O/'frozen/models.json')==SHA
 assert (D/'base.sha').read_text().strip()=='2d93ad1777171c096708d163b5c2e879b6f148f0'
 for name in ('draft','historical.csv'):link(O/name,D/name)
 (D/'frozen').mkdir(exist_ok=True)
 for name in ('models.json','ready.json'):link(O/'frozen'/name,D/'frozen'/name)
 link(O/'pre/mappings.json',D/'pre/mappings.json')
 assert (D/'pre/weights.rc').read_text().strip()=='0' and (D/'pre/checks.log').read_text().count(': OK')==42
 assert (D/'pre/weight.sha').read_text().split()[0]==R8SHA and (D/'draft/model-mtp.safetensors').samefile(WT)
 assert 'PASS all 246' in (D/'pre/cpu.log').read_text()
 prior=read(O/'manifest.json')
 assert platform.node()==prior['host']
 gpu=out(['nvidia-smi','--query-gpu=uuid,name','--format=csv,noheader']).splitlines()
 assert set(gpu)=={prior['cards'][role]+', NVIDIA GeForce RTX 4090' for role in 'BA'}
 models=read('frozen/models.json')['C3']
 m=md();assert len(m)==32
 x=read(AZ/'private/inputs.json')
 assert x.keys()==m.keys()
 bindings=[v for v in rows(O/'public/bindings.csv') if v['method']=='C3']
 assert len(bindings)==4
 for v in bindings:
  model=models[v['fold']]
  assert sig(model['heads'])==v['head_sha'] and sig(model['cost'])==v['cost_sha']
  assert len(model['test'])==8
  for key in model['test']:
   assert m[key]['fold']==v['fold'] and ids(x[key])==m[key]['ling_sha256']
   assert key not in model['train']+model['external']
   a=FZ/'raw/AR'/(key+'.json')
   assert sha(a)==read(FZ/'raw/AR/complete.json')['files'][key]
 table('public/bindings.csv',bindings)
 parent=read(O/'public/protocol.json')
 cfg={k:parent[k] for k in 'batch cache dtype head history inference_seed sampling sglang split tp weights'.split()}
 from reference import PRIMARY,METHODS,test
 assert test()>2000
 cfg.update(run=D.name,model=SHA,source=O.name,base=(D/'base.sha').read_text().strip(),seed=446,
    specification_sha=(D/'design.sha').read_text().strip(),design=METHODS,depths=list(range(1,16)),caps=[4096],primary=PRIMARY,
    protocol='P4.3+P4.4. C3 original, Q23 C5-10, A once, B step1, C step2, D dynamic, D0 no new fee in fitting. LOCK all reachable depths, CHECK to m+b<15. No shadow verify.',
    inputs='32 exposed, 31 on strict 246. 128 training sources. calibration fixed15 remaining>16 disjoint, order SHA256(446:key:anchor) ascending first64.',
    fit='nested by original fold, C3 base, Platt penalty .01 nonnegative slope, prompt equal, min4 per band. D2 ridge50 centered, folds disjoint, shared bands. No true-value max. fee signed paired median, median by prompt, median by training set, floor zero.',
    timing='natural pooled post-first. snapshot median of three synchronized ns from arm through extend. events independent. Fee fixed k=m+b, shared prefix [1..m], extra m+b only. First k3.',
    statistics='Geometric two-length ratios; prompt bootstrap within entropy,fold,band strata, 10000 draws, seed446, 95 and 99.375 percent. Primary family on A. Require corrected positive and B same direction.')
 put('protocol.json',cfg)
 jobs=[]
 def add(stage,card,key,method,rep):jobs.append(dict(seq=len(jobs),stage=stage,card=card,key=key,method=method,rep=rep))
 cost=[r['key'] for r in rows(O/'jobs.csv') if r['stage']=='cost']
 assert len(set(cost))==len(cost)==31
 for k in cost:add('price','A',k,'segments',0)
 deck=[]
 for j in ('8K','32K'):
  t=sorted(k for k in m if band(m[k])==j);assert len(t)==16
  random.Random(446).shuffle(t);deck.append(t)
 base=sum(map(list,zip(*deck)),[])
 for k in base:add('cal','B',k,'long15',0)
 for k in cost:add('panel','A',k,'online',0)
 for b in ('8K','32K'):
  k=next(k for k in cost if band(m[k])==b)
  add('gateB','B',k,'audit',0)
 for card in 'AB':
  for rep in range(3):
   for i,key in enumerate(base):
    j=(i+rep*3+4*(card=='B'))%9
    seq=METHODS[j:]+METHODS[:j]
    if (rep+(card=='B'))%2:seq.reverse()
    for method in seq:add('natural'+card,card,key,method,rep+1)
 table('jobs.csv',jobs)
 inputs=[{a:v[a] for a in ('key','entropy','fold','ling_sha256','group')} for v in m.values()]
 table('public/inputs.csv',inputs)
 put('manifest.json',dict(cards=prior['cards'],host=platform.node(),jobs=sha('jobs.csv'),protocol=sha('protocol.json'),prior=sha(O/'public/manifest.json'),start=time.time(),pre={n:sha(O/'frozen'/n) for n in ('models.json','ready.json','panel.json','train.json')},sha={p.name:sha(p) for p in D.glob('*.py')}))

def prepare(stage):
 root=D/stage
 assert not list((root/'receipts').glob('*.json'))
 for sub in ('private','results','ops','raw','receipts','src'):(root/sub).mkdir(exist_ok=True,parents=True)
 for n in ('fixed','results/inputs.csv','results/assets.json','results/tensor_hashes.json','private/inputs.json','raw/AR'):link(O/'naturalA'/n,root/n)
 for n in ['weights.rc','checks.log']:link(D/'pre'/n,root/'private'/n)
 (root/'raw'/Q).mkdir(exist_ok=True)
 tmp=Path('/dev/shm')/D.name/stage;tmp.mkdir(exist_ok=True,parents=True);link(tmp,root/'cache')
 prior=O/'naturalA';src=root/'src'
 assert sha(prior/'sources.json')=='43a7998821a79b25c0930e6a14262a1ad9602076f05efb6b8cb0a8c38bf059f7'
 for fname,h in read(prior/'sources.json').items():
  p=prior/'src'/fname;assert sha(p)==h
  shutil.copyfile(p,src/fname)
 adapt(src)
 put(root/'sources.json',{f.name:sha(f) for f in src.iterdir() if f.is_file()})
if __name__=='__main__':
 if not (D/'manifest.json').exists():freeze()
 for stage in sys.argv[1:]:prepare(stage)
 print('Ready',D.name)

