"""Freeze OOF-only costs and original P3 prompts. Does not enumerate the dataset."""
from pathlib import Path
import os,sys,copy,collections,hashlib,json,random,csv,shutil,array
D=Path(__file__).resolve().parent;root=D.parents[2];W=root/'run'/D.name;R=root/'results'/D.name
tag='gdn_mtp_v3_multiref_20261216_2140';old=root/'run'/tag;res=root/'results'/tag
src=root/'deployment_variants/20261216/gdn_mtp_v3_component_ablation'
sys.path.insert(0,str(src))
import policy as p
import numpy as np
def sha(b):return hashlib.sha256(b).hexdigest()
def h(x):return sha(json.dumps(x,sort_keys=True,separators=(',',':')).encode())
def get(f):return json.loads(f.read_bytes())
def put(f,v):
 b=(json.dumps(v,ensure_ascii=False,allow_nan=False,default=lambda x:x.tolist(),separators=(',',':'))+'\n').encode()
 assert not f.exists() or b==f.read_bytes(),f
 f.write_bytes(b)
assert p.N==2852 and len(set(p.ID))==128
bands=['speed32','speed8'];grid=[.09,.2,.4,.6,.8623298687114018,1.2,1.6,2.4,3.2]
ent=['svip-rule','svip-h2','svip-h4','svip-h6','svip-tuned','svip-h12','svip-h16','svip-h24','svip-h32']
arms=['fixed'+str(i) for i in range(1,16)]+ent+['svip-plus','svip-min2','svip-min3','c4','c4no','linear','linno','lean','noadd','risk','v3']
assert len(arms)==len(set(arms))==35
groups=['lean','v3','svip-tuned','svip-plus','svip-min2','svip-min3','fast','match','dev','noadd','c4','linear']
cfg=get(old/'config.json');man=get(res/'methods.json');assert sha((old/'config.json').read_bytes())==man['config']
panel=get(old/'high/new-test.json');tokens=get(old/'high/input-tokens.json')
pub={r['key']:r for r in csv.DictReader((res/'panel_high.csv').open())}
assert len(pub)==len(panel['prompts'])==len(tokens)==64
assert len(set(i['source_id']for i in panel['prompts']))==len(set(i['prompt_id']for i in panel['prompts']))==64
bnds={};folds={};fitrows=[];meta={}
for band in bands:
 for mask in [7,11,13,14,15]:
  fp=p.path('F1b',mask,'all');assert fp.exists() and (p.u/'oof'/(fp.stem+'.npy')).exists()
 q=p.Rule('S3',feat='F1b',cost='C4');i=p.I(band);pred=p.cross('F1b',15,band,False)
 pr=p.choose_price(band,15,-1);cost=p.price(band,15,-1)
 assert np.all(np.diff(pred,axis=-1)<=0)
 a=cfg['live'][band]['lean'];lin=cfg['live'][band]['linear']
 assert a['feature']=='F1b' and not a['steps'] and a['heads']==lin['heads']==cfg['live'][band]['noadd']['heads']
 slope=np.diff(lin['total']['1']);assert np.ptp(slope)<1e-10
 mism=tie=0
 for m in range(1,15):
  assert np.allclose(a['total'][str(m)],cost['rho']*(cost['c']+cost['delta'][m,1:])[m-1:],atol=1e-10)
  assert np.allclose(lin['total'][str(m)],cost['rho']*cost['linear'][m-1:])
  z=pred[:,m-1].astype(float);width=1+np.cumsum(z,1)[:,m-1:]-lin['total'][str(m)]
  best=width.argmax(1)+m;simple=m+(z[:,m:]>slope[0]).sum(1)
  mism+=int(sum(best!=simple));tie+=int(np.count_nonzero(np.isclose(z[:,m:],slope[0],atol=1e-7,rtol=0)))
 winners={}
 for kind in ['C4','risk']:
  curves=[]
  for th in np.arange(.1,.91,.1):
   if kind=='C4':moves=p.policy(q,pr,i,pred,{},th=th)
   else:
    moves=np.zeros((len(i),16),dtype=int)
    for m in range(1,15):moves[:,m]=np.where(1.-pred[:,m-1,m-1].astype(float)>th,m,-1)
   run=p.ledger(q,pr,i,moves)
   rate=p.rate(run['n'],run['t']);curves.append((th,rate))
   fitrows.append(dict(group=band,method=kind,threshold=th,n=len(i),train_tps=rate,avg_k=run['k'].mean()))
  winners[kind]=float(max(curves,key=lambda r:r[1])[0])
 assert winners['C4']==p.fullfit(q,band,15,-1)['th']
 meta[band]=dict(choices=winners,calibration_n=len(i),folds=h(p.F[i].tolist()),pred=sha(pred.tobytes()),slope=slope[0],mismatches=mism,near_tie=tie,rho=cost['rho'],heads=h(a['heads']),c9=h(a['total']),c5=h(lin['total']))
 cfg['bounds'][band].update(dict(zip(ent,grid)),**winners)
 for name in ['svip-plus','svip-min2','svip-min3']:cfg['bounds'][band][name]=grid[4]
 for name in ['c4','c4no','risk','linno']:
  cfg['live'][band][name]=copy.deepcopy(lin if name=='linno' else a)
 cfg['methods'][band]=arms
 for x in arms:cfg['kmin'][x]=1
 rng=random.Random(446);items=[r for r in panel['prompts'] if r['group']==band]
 for n in range(4):
  v=sorted((r for r in items if r['stratum']==n),key=lambda t:t['prompt_id']);assert len(v)==8
  rng.shuffle(v)
  for j,u in enumerate(v):
   k=u['key'];ids=tokens[k]['input_ids']
   assert u['task']=='open_books' and u['input_sha256']==tokens[k]['input_sha256']==pub[k]['input_sha256']==sha(array.array('I',ids).tobytes())
   assert len(ids)==u['prompt_tokens'] and len(ids)+4096+16<=40750
   folds[k]=dict(group=band,fold=j%4,stratum=n,device=u['device'],input_sha256=u['input_sha256'],length=len(ids),prompt_id=u['prompt_id'],source_id=u['source_id'])
for g in bands:
 assert collections.Counter(t['fold'] for t in folds.values() if t['group']==g)=={i:8 for i in range(4)}
cfg.update(pilot_main=arms,mr_refs=['lean','v3','svip-tuned'],natural=groups)
for item in cfg['cpu_checks']:
 assert set(item['rules'])=={'lean','double','v3','forced','svip-tuned'}
for f in ['new-test.json','input-tokens.json']:
 shutil.copyfile(old/'high'/f,W/f)
put(W/'config.json',cfg);put(W/'folds.json',folds);put(R/'folds.json',folds)
put(R/'methods.json',dict(methods=arms,natural=groups,SVIP=dict(zip(ent,grid)),calibration=meta,base=man['config'],controller=sha((W/'config.json').read_bytes()),revision=panel['revision'],frozen_inputs=sha((W/'input-tokens.json').read_bytes()),model=panel['archived_manifest']['model'],original=tag))
with (R/'calibration.csv').open('w')as f:
 out=csv.DictWriter(f,fieldnames=fitrows[0]);out.writeheader();out.writerows(fitrows)
print([(g,t['choices'],t['slope'],t['near_tie'],t['mismatches'])for g,t in meta.items()])
print('max prompt',max(x['length']for x in folds.values()))
