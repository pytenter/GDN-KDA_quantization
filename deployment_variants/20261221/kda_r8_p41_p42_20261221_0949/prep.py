"""Prepare new workspaces only. No model, input or old source is modified."""
from lib4 import *
import platform,random
def link(src,dest):
 src=Path(src).resolve(strict=True);dest=Path(dest)
 if not dest.exists():dest.symlink_to(src)
 assert dest.samefile(src)
def freeze():
 assert (D/'pre/pass').exists()
 assert sha(WT)==R8SHA and sha(Y/'results/models.json')==OLD
 assert sha(Y/'results/extra_inputs.csv')=='1ebc3dd7d12891c2e4e82b3c77e52e571c855aa0aff65d40ee2385516785c2cc'
 assert sha(AZ/'fixed/inputs.csv')=='dc6cfb6c857ae3bef9f114e14f26d4d5b0c3adc4a82e0ee21546adaff28de2f5'
 assert sha(AZ/'fixed/natural.csv')=='af67b0fd1a84e73787f521845fcdd1c214ad13586f8aae73c7b75dd9e7471ebc'
 assert rows(D/'historical.csv')==rows(AZ/'results/native_scores.csv')
 a=next(AZ.glob('ops/quality-R8_b08_lr2e-05-*/manifest.json'));assert (a.parent/'exit.rc').read_text().strip()=='0'
 host=read(Y/'private/host.json');assert platform.node()==host['host']
 gpu=host['gpu'];assert len(set(gpu))==2 and gpu[1]=='GPU-'+read(a)['uuid'].removeprefix('GPU-')
 smi=out(['nvidia-smi','--query-gpu=uuid,name','--format=csv,noheader']).splitlines()
 assert set(smi)=={g+', NVIDIA GeForce RTX 4090' for g in gpu}
 put(D/'pre/mappings.json',read(a.parent/'sidecar.json')['translated'])
 panel=labels();meta=md();train=rows(Y/'results/extra_inputs.csv');extra=[r['key'] for r in train]
 seven={r['key']:r for r in rows(Y/'results/inputs.csv')}
 assert len(meta)==32 and len(set(extra))==128 and set(meta)<=set(seven) and set(seven).isdisjoint(extra) and len(seven)==128
 assert all(meta[k]['ling_sha256']==seven[k]['ling_sha256'] for k in meta)
 assert all(r['role']=='train' for r in train)
 assert len(panel)==246 and Counter(band(meta[k]) for k,a0 in panel)=={'8K':127,'32K':119}
 assert {(r['key'],int(r['anchor']),r['prefix_sha']) for r in rows(AZ/'fixed/anchor_map.csv') if r['oct']==r['strict']=='1'}=={(*ix,r['prefix_sha']) for ix,r in panel.items()}
 assert len({k for k,x in panel})==31
 inputs=read(AZ/'private/inputs.json');ar=read(FZ/'raw/AR/complete.json')
 refs={r['key']:r for r in rows(AZ/'fixed/natural.csv') if r['arm']=='A1' and r['repeat']=='1'}
 for k in meta:
  p=FZ/'raw/AR'/(k+'.json');doc=read(p)
  assert ar['files'][k]==sha(p) and ids(inputs[k])==doc['input_sha']==refs[k]['input_sha']
  assert ids(doc['ids'])==doc['output_sha']==refs[k]['output_sha'] and doc['n']==int(refs[k]['n'])
 for arm in ['A','R4']:
  z=[r for r in rows('r4.csv') if r['arm']==arm]
  assert len(z)==3690 and {(r['selected'],r['m']) for r in z}=={('2','1')}
 protocol=dict(version='P4.1+P4.2/R8',run=D.name,seed=446,inference_seed=1,head=Q,weights=R8SHA,old=OLD,git=read('reference.json')['base'],
  tp=1,batch=1,sglang='0.5.19',dtype='BF16 KV+weights, FP32 KDA',split=[16,16],cache=32,history='full',sampling='nonthinking greedy top1 EOS',caps=[192,4096],
  design=dict(C0=['old','old'],C1=['new','old'],C2=['old','new'],C3=['new','new']),stop='C5-11 kmax=15',
  main=['A:C3/Segmented3','A:C3/Native3'],secondary='B same frozen C3',gain='geometric mean of length ratios - 1',
  safety='independent prompt pairs stratified by band, entropy, fold. 10000 replicates seed 446. both 97.5% lower bounds>0 and both bands positive and A1 exact', 
  timing='branch synchronized launch through extend incl commit excluding restore and setup. median of three, C5 fit mean of three. natural first nonempty to last packet, all repeats pooled',
  resume='process lock + immutable per-unit SHA + engine return checks. bounded infrastructure retries. interrupted units not formal until validated.',
  fixed_ks=list(range(1,16)),ranges=[[2,3],[3,4,5],[2,3,4],[2,3,4,5],list(range(1,6)),list(range(2,16)),list(range(1,16))],
  calibration='m1,2 j3..5 absolute predicted survival minus marginal charge <=0.05',
  selected='R8 existing only, no training except F1b; no unexposed prompts')
 put('protocol.json',protocol)
 jobs=[]
 def add(stage,card,key,method,rep):
  jobs.append(dict(seq=len(jobs),stage=stage,card=card,key=key,method=method,rep=rep))
 keys=sorted({k for k,t in panel},key=lambda k:(int(refs[k]['n']),k))
 for k in keys:add('collectA','A',k,'fixed1-15',0)
 for k in extra:add('collectB','B',k,'R8-train',0)
 for k in keys:add('cost','A',k,'C0-C3',0)
 for card in 'AB':
  arms=['Native3','Segmented3','C3']+(['C0','C1','C2'] if card=='A' else [])
  for rep in range(3):
   order=list(meta);random.Random(446+rep).shuffle(order)
   for ix,k in enumerate(order):
    j=(rep+ix)%len(arms);seq=arms[j:]+arms[:j]
    if rep==1:seq.reverse()
    for m in seq:add('natural'+card,card,k,m,rep+1)
 table('jobs.csv',jobs)
 put('manifest.json',dict(cards={'A':gpu[1],'B':gpu[0]},host=host['host'],prior=a,paths={k:os.environ.get(k) for k in ['Y','FZ','AZ','KDA_DATA_ROOT','PY','P2_TOOLCHAIN_ROOT','P2_TARGET','P2_DRAFT','R8']},source=read('reference.json'),args='bash p4.sh start',jobs=sha('jobs.csv'),protocol=sha('protocol.json'),inputs={str(f):sha(f) for f in [AZ/'fixed'/p for p in ('inputs.csv','anchor_map.csv','natural.csv','weights.csv','panel.csv')]+[Y/'results/extra_inputs.csv',AZ/'results/tensor_hashes.json',FZ/'raw/AR/complete.json',D/'historical.csv']},prior_scores=sha('historical.csv'),start=time.time()))
def prepare(stage):
 root=D/stage
 for sub in ('private','results','ops','raw','receipts','src'):(root/sub).mkdir(exist_ok=True,parents=True)
 for name in ['inputs.csv','assets.json']:link(AZ/'fixed'/name,root/'results'/name)
 for name in ['extra_inputs.csv','models.json']:link(Y/'results'/name,root/'results'/name)
 link(AZ/'results/tensor_hashes.json',root/'results/tensor_hashes.json')
 for name in ['weights.rc','checks.log']:link(D/'pre'/name,root/'private'/name)
 link(AZ/'fixed',root/'fixed');link(AZ/'private/inputs.json',root/'private/inputs.json')
 link(D/'pre/private/extra.json',root/'private/extra.json');link(FZ/'raw/AR',root/'raw/AR')
 (root/'raw'/Q).mkdir(exist_ok=True)
 tmp=Path('/dev/shm')/D.name/stage;tmp.mkdir(exist_ok=True,parents=True)
 link(tmp,root/'cache')
 if stage=='collectA':orig=FZ/'incremental/src'
 else:orig=Y/'private/src-collect'
 src=root/'src'
 def patch(f,old,new):
  p=src/f;s=p.read_text();assert s.count(old)==1,(f,old)
  p.write_text(s.replace(old,new))
 for f in [*orig.glob('*.py'),orig/'single.sh']:shutil.copyfile(f,src/f.name)
 shutil.copyfile(AZ/'src/quality_taps.py',src/'quality_taps.py')
 for f in ('lib4.py','execute4.py'):shutil.copyfile(D/f,src/f)
 patch('single.sh','export PYTHONPATH=', 'export TMPDIR="$PWD/cache/tmp" HF_MODULES_CACHE="$PWD/cache/hf"\nmkdir -p "$TMPDIR"\nexport PYTHONPATH=')
 patch('single.sh','"$PY" -uB src/runner.py "$@"','"$PY" -uB src/execute4.py physical\n"$PY" -uB src/runner.py "$@"')
 patch('runner.py','opts=flags(assets,'+('39761' if stage=='collectA' else '41770+int(os.environ["SLOT"])*50')+')','opts=flags(assets,int(os.environ["P4_PORT"]))')
 patch('runner.py','import execution\n   execution.go','import execute4 as execution\n   execution.go')
 patch('runner.py',"put(dest/'manifest.json',manifest)", "manifest.update(pid=os.getpid(),visible=os.environ['CUDA_VISIBLE_DEVICES']);put(dest/'manifest.json',manifest)")
 if stage=='collectA':
  shutil.copyfile(D/'extra4.py',src/'extra.py')
  patch('quality_probe.py',"  if not c.get('hot'):\n   branch(15,True);c['hot']=True","  if not c.get('hot'):\n   for kk in range(1,16):branch(kk,True)\n   c['hot']=True")
  patch('quality_probe.py',"  if smoke:\n   for k in [1,3,5]:\n    branch(k)","  if smoke:\n   for k in [1,3,5]:\n    seq,acc,em=branch(k);assert seq==chain[:k] and acc==min(k,n-1)+1 and em==out[:acc]")
 else:
  patch('worker.py',' if block in (\'B\',\'N3T\'):grouped.install()',""" import quality_taps
 quality_taps.watch_load(BailingMoeForCausalLMNextN)
 if block in ('B','N3T'):grouped.install()""")
  if stage=='collectB':
   patch('worker.py',"  if mode=='collect':control['inspect']=True","""  if mode=='collect':
   control['inspect']=True
   from execute4 import statekey
   checkpoint=statekey(worker,b)""")
   patch('worker.py','   from train_receipts import harvest\n   harvest(online,control,out,seg,rid,key,i,b)',"""   from execute4 import sample
   sample(control,out,seg,b,checkpoint)""")
  else:
   import online_patch
   online_patch.install(src,stage,patch)
 for f in src.glob('*.py'): compile(f.read_bytes(),str(f),'exec')
 put(root/'sources.json',{f.name:sha(f) for f in src.iterdir() if f.is_file()})
if __name__=='__main__':
 if not Path('manifest.json').exists():freeze()
 assert sha('jobs.csv')==read('manifest.json')['jobs']
 for stage in sys.argv[1:]:prepare(stage)
