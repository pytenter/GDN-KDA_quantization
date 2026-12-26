from core import *
import subprocess
TAGS=['qualAR','qualSD','AR','force','cal','timed']
def band(x):return 'speed'+x['dataset'][:-1]
def rid(q):return ':'.join(['early',band(q),q['unit'],q['method'],q['rep']])
def root(m):return R/'deploy'/m
def path(m,t):return root(m)/'out'/t
def getplan(m,t):return rd(root(m)/'plans'/(t+'.json'))[t]
def authority():
 dev=os.environ['P01_UUID'];assert dev==os.environ['CUDA_VISIBLE_DEVICES']
 assert subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=uuid','--format=csv,noheader'],text=True).strip()==dev
 return dev
def prepare():
 cpu();dev=authority()
 assert (R/'checks/weights.ok').exists()
 pr=Path(os.environ['PRE'])/'previous';pilot=Path(os.environ['PILOT']);archive=next(Path(os.environ['P4']).glob('*_speed'))
 assert sha(archive/'selection.csv')==PANEL
 items=panel();devices=rd(pilot/'identity.json');base=rd(pilot/'protocol.json')
 assert base['devices'][0]==dev and (pr/'manifest.private.json').exists()
 qmap=[dict(r,old_gpu=r['gpu'],gpu=0) for r in items];same(R/'mapping.csv',csvb(qmap))
 jobs=sum([rows(m)for m in MODELS],[]);same(R/'jobs.csv',csvb([q for q in jobs if not q['stage'].startswith('qual')]))
 same(R/'qualification.csv',csvb([q for q in jobs if q['stage'].startswith('qual')]))
 hashes={};env={'device':dev,'python':sys.executable,'source':sha(pr/'manifest.private.json'),'models':base['models'],'origin':sha(Path((R/'ops/origin').read_text().strip())/'base.sh')}
 for m in MODELS:
  w=root(m);old=pr/'deploy/P2'/m;d=archive/'deploy'/m;f=w/'frozen.json'
  assert sha(old/'src/online3.py')=='14e6a7badd0090a9ef9c70ef4d2e93048ef540fb24e682f3bd51ad27d68c9ea1'
  assert sha(f)==sha(old/'frozen.json')==sha(d/'frozen.json')
  cfg=rd(f);assert cfg['cap']==15
  for group in ['speed8','speed32']:
   for method in [FULL,STATIC]:
    rule=cfg['live'][group][method]
    assert rule['p12_tau']==.4 and rule['feature']=='F1b' and rule['schedule']==list(range(1,15))
   assert cfg['live'][group][FULL]['heads']==cfg['live'][group][STATIC]['heads']
  plan=rd(d/'new-test.json');tok=rd(d/'input-tokens.json')
  warm=rd(d/'plans/qualAR0.json')['qualAR0']['warm']
  assert set(tok)==set(x['unit'] for x in items)|{'qzero','qmix','qchain','q32'}|set(warm.values())
  assert plan['archived_manifest']['model']==base['models'][m]['model']
  for row in items:
   t=tok[row['unit']];assert len(t['input_ids'])==int(row['length']) and ih(t['input_ids'])==row['fingerprint']==t['input_sha256']
  tok.update({'q8long':tok[warm['speed8']],'q32long':tok[warm['speed32']]})
  groups={x['unit']:band(x) for x in jobs if x['model']==m}
  cases=[dict(key=k,unit=k,role='test',group=v,input_sha256=ih(tok[k]['input_ids']))for k,v in groups.items()]
  assert all(t['input_sha256']==ih(t['input_ids']) for t in tok.values())
  same(w/'new-test.json',dict(archived_manifest=plan['archived_manifest'],prompts=cases))
  same(w/'input-tokens.json',tok);same(w/'folds.json',{**{x['unit']:int(x['fold']) for x in items},**{k:-1 for k in groups if k.startswith('q')}})
  weights=pr/f'repo/results/gdn_ablation384_20261223_1607/data/{m}.sha256'
  paths=sorted((w/'src').glob('*.py'))+[w/x for x in ['frozen.json','new-test.json','input-tokens.json','folds.json']]
  hashes[m]={'frozen':sha(f),'main':sha(w/'src/online3.py'),'source':sha(old/'src/online3.py'),'pilot':sha(pilot/'deploy'/m/'src/online3.py'),'weights':sha(weights),'model':base['models'][m]['model'],'tokenizer':sha(Path(os.environ['PRE'])/f'models/Qwen3.5-{m}/tokenizer.json'),'head':digest(blob(base['models'][m]['mtp'][0])),'tokens':sha(w/'input-tokens.json')}
  same(w/'engine.sha256',''.join(f'{sha(p)}  {p.relative_to(w)}\n' for p in paths).encode())
  for t in TAGS:
   sub=[q for q in jobs if q['model']==m and q['stage']==t]
   jd=dict(device=0,band='speed8',keys=list(dict.fromkeys(q['unit']for q in sub)),jobs=[[q['unit'],q['method'],int(q['rep'])] for q in sub],
    mode='test',meta={':'.join([q['unit'],q['method'],q['rep']]):q for q in sub},methods=list(dict.fromkeys(q['method']for q in sub)),rep=0,warm=warm,schedules={})
   if t=='qualSD':
    for q in sub:
     if q['method']==SHUF:jd['schedules'][rid(q)]=[2,3,5,8,12,15,4,7,14]*20
   if t!='timed':lock(m,t,jd)
   else:same(w/'plans/timed.base',jd)
 same(R/'identity.json',env)
 h={str(p.relative_to(R)):sha(p) for p in sorted((R/'code').iterdir())if p.is_file() and p.name not in ('reports.py','recompute.py','package.py')}
 sig=dict(experiment='P0-1 dynamic depth, single GPU',source='d212a163265c71e4757d1772ff93dac642b896c9',models=hashes,code=h,
    pilot='gdn_window_pilot_gpu0_20261225_185945',controls='gdn_tau40_4bench_20261224_1953',panel=sha(R/'panel.csv'),jobs=sha(R/'jobs.csv'),qualification=sha(R/'qualification.csv'),
    gpu='NVIDIA GeForce RTX 4090',physical=0,tp=1,batch=1,sglang='0.5.19',compiler='GCC 11',compact_steps=14,AR='aligned2',KV='full bfloat16',weights='bfloat16',state='FP32 ReplaySSM 32',graph=True,split_kv=[32,32],max_k=15,chain='NEXTN top1',policy='F1b linearTau11',tau=.40,fixed=FIX,decode='greedy top_k1 seed1 nonthinking natural EOS 4096',history_cache=False,
    permutation='within prompt exact + 1000 PCG64(446), before+16 < length',online='six other-fold donors same length,entropy and model, sorted by unit, full cycles SHA256(seed|model|dataset|unit|cycle) big endian PCG64',seeds=SEEDS,primary=['delivery delta vs exact permutation','decode throughput ratio vs shuffled'],qualdetails='per model AR equivalence and identical snapshot checks for both bands, ring, EOS and length, 2..16 captured, 1..14 decision steps',
    acceptance='no missing, duplicates or mismatches. 704=64 AR + 64 force + 64 calibration + 512 timed SD. bootstrap paired prompt, stratified entropy, shared all repeats',bootstrap=10000,seed=446,ci=[.95,.99375])
 same(R/'protocol.json',sig)
 print('READY',len(jobs),len(items),len(groups))
def lock(m,t,jd):
 w=root(m)/'plans';same(w/(t+'.json'),{t:jd});same(w/(t+'.sha'),(sha(w/(t+'.json'))+'\n').encode())
def makeplans(m):
 sub=panel();z={}
 for q in rows(m):
  if q['stage']!='cal':continue
  f=rid(q)+'.json';p=path(m,'cal')
  assert sha(p/'rounds'/f)==rd(p/'requests'/f)['rounds_sha256']
  z[q['unit']]=[r['k'] for r in rd(p/'rounds'/f)]
 jd=rd(root(m)/'plans/timed.base');prov=[]
 for x in sub:
  u=x['unit'];donors=sources(sub,x);pool=sum((z[v]for v in donors),[])
  for r,seed in enumerate(SEEDS):
   seq=shuffled(pool,seed,m,x['dataset'],u)
   jd['schedules'][f'early:{band(x)}:{u}:shuffled:{r}']=seq
   prov.append(dict(model=m,unit=u,fold=x['fold'],dataset=x['dataset'],stratum=x['stratum'],seed=seed,donors=' '.join(donors),pool=len(pool),pool_sha=digest(bytes(pool)),plan_sha=digest(bytes(seq))))
 same(R/'data'/(m+'_donors.csv'),csvb(prov))
 lock(m,'timed',jd)
if __name__=='__main__':prepare()

