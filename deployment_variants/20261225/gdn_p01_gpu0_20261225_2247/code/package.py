"""Build only sanitized ledgers. Private receipts are re-opened, not exported."""
from audit01 import *
from drive import verify
import importlib.util,tempfile,zipfile,shutil,subprocess,gzip,re
def importcalc(path):
 s=importlib.util.spec_from_file_location("pub",path);mod=importlib.util.module_from_spec(s);s.loader.exec_module(mod);return mod
def logitcheck(cfg,band,rs):
 # second CPU check using causal slices only. No logits or confidence leaves the host.
 cnt=0
 for j in range(1,15):
  use=[y for y in rs if y['side_k']>j]
  if not use:break
  h=cfg['live'][band][FULL]['heads'][str(j)]
  x=np.asarray([r['p1b'][:j]for r in use],dtype=np.float32)
  z=np.clip((x-np.asarray(h['mu'],np.float32))/np.asarray(h['sd'],np.float32),-12,12)
  for i,(w,b) in enumerate(h['layers']):z=(np.maximum(z,0) if i else z)@np.asarray(w,np.float32)+np.asarray(b,np.float32)
  s=np.minimum.accumulate(1/(1+np.exp(-np.clip(z,-80,80))),axis=1)
  v=np.pad((s[:,j:]-np.float32(.4)).cumsum(axis=1),((0,0),(1,0)))
  star=v.argmax(axis=1)+j
  raw=np.where(star==j,j+16,np.where(star==j+1,j+1,-1))
  gold=np.array([r['raw_words'][j-1] for r in use])
  if not np.array_equal(raw,gold):
   i=int(np.flatnonzero(raw!=gold)[0]);raise AssertionError(('side action',j,i,int(raw[i]),int(gold[i]),use[i]['before']))
  cnt+=len(use)
 return cnt
def assemble(P):
 verify();rec=[];anon={x['unit']:'U%02d'%i for i,x in enumerate(panel(),1)};roles={};assert len(anon)==32
 def A(q):
  t=q['stage'];a=q['method']
  if t=='force':return 'FORCE15'
  if t=='cal':return 'CAL'
  if a.startswith('fixed'):return 'Fixed'
  return {'ar':'A1',FULL:'FULL40',SHUF:'SHUFFLED',STATIC:'STATIC40'}[a]
 write(P/'units.csv',csvb([dict(unit=anon[x['unit']],key=x['unit'],dataset=x['dataset'],fold=x['fold'],stratum=x['stratum'],length=x['length'])for x in panel()]))
 provenance=[];parts=[];snap=[];facts={};stats=Counter()
 with gzip.open(P/'rounds.csv.gz','wt',encoding='utf8',newline='') as fw,gzip.open(P/'anchors.csv.gz','wt',encoding='utf8',newline='') as fa:
  w=csv.writer(fw,lineterminator='\n');u=csv.writer(fa,lineterminator='\n')
  w.writerow('request index before k L delivered width graph steps side_k raw applied plan_index sync_ns switch_ns'.split())
  u.writerow('model unit index before k L15 valid'.split())
  def emit(j,x,rs):
   a=A(j);m=j['model'];unit=anon[j['unit']];idx=len(rec)+1;timed=a not in ['FORCE15','CAL']
   dec=sum(len(y['decisions'])for y in rs)
   cg=sum(1 for y in rs for b,e in zip(y.get('raw_words',[]),y['actions']) if (b-15 if b>15 else b)!=e)
   v=Counter(y['k'] for y in rs)
   row=dict(request=idx,model=m,unit=unit,dataset=j['dataset'],fold=j['fold'],stratum=j['stratum'],gpu=0,method=a,rep=j['rep'],seed=j['seed'],first_arm={FULL:'FULL40',SHUF:'SHUFFLED','':''}[j['first']],input=x['input_tokens'],output=x['output_tokens'],cap=x['limit'],first=x['first_tokens'],stop=x['finish']['type'],matches_A1=1,
    seconds=x['seconds'] if timed else '',ttft=x['ttft'] if timed else '',decode_s=x['decode_seconds'] if timed else '',rounds=len(rs),verifies=x.get('verify_count')or 0,proposed=x.get('proposed',0),accepted=x.get('accepted',0),decisions=dec,sync_ns=sum(y['sync_ns']for y in rs),switch_ns=sum(y['switch_ns']for y in rs),changed=cg,hist=' '.join(str(v[z])for z in range(1,16)))
   rec.append(row)
   if a=='FORCE15':
    stats[m+'_side_checked']+=logitcheck(cfg,band(j),rs)
    ks=[];ls=[]
   for i,y in enumerate(rs):
    k=y['k'];l=y['accepted'];pos=y['before']
    w.writerow([idx,i,pos,k,l,y['after']-pos,y['verify_width'],int(y['graph']),y['draft_graph_steps'],y.get('side_k',''),' '.join(map(str,y.get('raw_words',[]))),' '.join(map(str,y['actions'])),y.get('plan_index',''),y['sync_ns'],y['switch_ns']])
    if a=='FORCE15':
     ok=eligible(x['output_tokens'],pos);u.writerow([m,unit,i,pos,y['side_k'],l,int(ok)])
     if ok:ks.append(y['side_k']);ls.append(l)
   if a=='FORCE15':
    o,e,mc,sd=perm(ks,ls)if ks else (None,)*4
    parts.append(dict(model=m,unit=unit,starts=len(ks),excluded=len(rs)-len(ks),draft_budget=sum(ks),distinct=len(set(ks)),perm_checks=1000 if ks else 0,orig=o,permuted=e,mc=mc,mc_se=sd))
  for m in MODELS:
   cfg=rd(root(m)/'frozen.json')
   makeplans(m)
   for tag in TAGS:validate(m,tag,emit=emit if not tag.startswith('qual') else None)
   facts[m]=rd(R/'checks'/f'{m}_qualified.json')
   for f in sorted(path(m,'qualSD').glob('branch_*.json')):
    z=rd(f)
    snap.append(dict(model=m,band=z['group'],sample=z['unit'],turn=z['turn'],k=z['k'],L15=z['L15'],widths=' '.join(map(str,z['widths'])),match=int(z['candidate_prefix'] and z['accepted'] and z['matched_controls'] and z['restored'] and z['history'])))
   for x in readcsv(R/'data'/f'{m}_donors.csv'):
    provenance.append(dict(**{k:v for k,v in x.items() if k not in ('unit','donors')},unit=anon[x['unit']],donors=' '.join(sorted(anon[y]for y in x['donors'].split()))))
 assert len(rec)==704 and len(parts)==64 and len(provenance)==192
 assert len([x for x in rec if x['method']in('FULL40','SHUFFLED')])==384
 write(P/'sources.csv',csvb(provenance));write(P/'measurements.csv',csvb(rec))
 write(P/'budget_checks.csv',csvb(parts));write(P/'qualification.csv',csvb(snap))
 write(P/'protocol.json',(R/'protocol.json').read_bytes())
 info=rd(path('9B','AR')/'manifest.json')
 events=[json.loads(z)for z in open(R/'ops/events.jsonl')]
 tr=[dict(event=x['phase'],type=x.get('kind',''),model=x.get('model',''),stage=x.get('tag',''),attempt=x.get('attempt',''))for x in events if x['phase'] in ('STOP','EXIT','RUN')]
 start=rd(R/'ops/started.json')['epoch']
 finish=max((path(m,'timed')/'complete.json').stat().st_mtime for m in MODELS)
 env={k:info[k]for k in ['sglang','torch','cuda','triton','gpu']}
 for m in MODELS:
  for t in TAGS:
   v=rd(path(m,t)/'manifest.json');assert all(v[k]==val for k,val in env.items())
 write(P/'audit.json',dict(physical=0,visible=1,uuid_verified=True,environment=env,qualified=facts,counts=dict(stats),paired=192,formal=576,measured_speculative_matches=512,auxiliary_matches=128,elapsed_through_generation_s=finish-start,events=tr,fix=(R/'ops/correction.txt').read_text().strip()))
 return parts
def primary(parts,res,public):
 for x in res['per_unit']:
  v=next(q for q in parts if q['model']==x['model'] and q['unit']==x['unit'])
  assert v['starts']==x['starts'] and v['excluded']==x['tail']
  if v['starts']:
   for a,b in [('orig','orig'),('perm','permuted'),('mc','mc')]:
    assert abs(x[a]-v[b])<1e-10
 for x in res['paired']:
  if x['baseline']!='SHUFFLED':continue
  def rate(kind):
   n=t=0.
   for y in readcsv(public/'measurements.csv'):
    if y['model']==x['model'] and y['dataset']==x['dataset'] and y['method']==kind:
     n+=int(y['output'])-int(x['metric']=='decode')
     t+=float(y['seconds'])-(float(y['ttft']) if x['metric']=='decode' else 0)
   return n/t
  assert abs(100*(rate('FULL40')/rate('SHUFFLED')-1)-x['pct'])<1e-8
def paper(P):
 source=r'''\documentclass[10pt,a4paper]{article}
\usepackage[margin=16mm]{geometry}
\usepackage{booktabs,graphicx}
\pagestyle{empty}
\begin{document}
\section*{Prefix allocation at a fixed draft budget}
\input{A}
\paragraph{Protocol.} Each common prefix is taken from a forced 15-draft trajectory. The subscript $p$ indicates the exact within-prompt permutation expectation. The tail excludes starts with 16 or fewer remaining tokens. Mean delivery $D$ includes one additional target token. Effects in this table measure allocation, not wall-clock performance.
\clearpage
\section*{Natural generation on one RTX 4090}
\input{B_9B}
\input{B_4B}
\paragraph{Protocol.} Each model uses the same 32 development prompts. Decoding is greedy up to EOS or 4,096 output tokens. FULL40 and SHUFFLED run three times per prompt. All other methods run once. The randomized plan uses six other-fold calibration prompts matched by model, input length band and entropy. Realized budgets may differ. Times for control and switching are included.
\end{document}
'''
 write(P/'paper.tex',source)
 if shutil.which('pdflatex'):
  with tempfile.TemporaryDirectory(dir=R) as tmp:
   for p in P.glob('*.tex'):shutil.copy(p,tmp)
   e=dict(os.environ,SOURCE_DATE_EPOCH='1704067200',FORCE_SOURCE_DATE='1')
   for i in range(2):
    with open(R/'log'/f'pdflatex-{i}.log','wb')as out:
     subprocess.run(['pdflatex','-no-shell-escape','-halt-on-error','-interaction=nonstopmode','paper.tex'],cwd=tmp,stdout=out,stderr=subprocess.STDOUT,check=True,env=e)
   assert 'Overfull' not in (Path(tmp)/'paper.log').read_text()
   shutil.copyfile(Path(tmp)/'paper.pdf',P/'paper.pdf')
def package():
 P=Path(tempfile.mkdtemp(prefix='build_',dir=R))/'P01_GPU0_Results';P.mkdir()
 parts=assemble(P)
 shutil.copyfile(R/'code/recompute.py',P/'recompute.py')
 mod=importcalc(P/'recompute.py')
 rr=mod.reduce()
 primary(parts,rr,P)
 for name,v in rr.items():write(P/(name+'.csv'),csvb(v))
 for n,s in mod.tables(rr).items():write(P/n,s)
 paper(P)
 write(P/'README.md','''# P0-1 脱敏结果与复核

在包根目录使用 Python 3.10+ 和 NumPy，执行 python3 -B recompute.py。先核对 SHA-256，再从脱敏回执、逐轮动作和折号重新生成深度计划，逐题重算精确置换、1,000 次预算检验和分层统计。A 表针对共同起点。B 表针对真实自然生成。题目标签采用 U01 至 U32，units.csv 仅保留开发集公开键以复算子种子。除方法与计时外，数据文件不含题面、答案、候选 ID 或特征。采集与校准的请求时长不导出，也不计入吞吐。

code 目录保存运行的增量实现及审计修订，依赖已授权单卡环境的历史 Pilot 引擎和冻结控制器，不能从本包恢复模型或原始输入。start.sh 的主机锁路径替换为变量，脚本文件去掉主机解释器路径，须以 bash 启动。见 protocol.json 中原始文件摘要。audit.json 中记录资格计数、物理设备检查和各次启动状态。论文表使用 booktabs 和 graphicx，可在新目录中用 pdflatex -no-shell-escape paper.tex 编译。

rounds.csv.gz 使用从 0 起的轮号。L 表示首拒前的草稿命中数，delivered 保留真实尾部裁剪。raw 为每一步原始预测读回，-1 表示继续，m+1 表示锁定，m+16 表示补齐后锁定。applied 是执行的动作。FORCE15 只记录锁定前实际查询的决策，锁定后继续采集。SHUFFLED 按本轮计划执行，原读回结果不会影响未来计划。原始可见特征、候选和 token 级核验记录仅在授权机保存。
''')
 paths=['core.py','branches.py','online3.patch','drive.py','plan01.py','patch.py','start.sh','worker.sh','audit01.py']
 for n in paths:
  v=(R/'code'/n).read_text().replace('#!/usr/bin/env bash\n','').replace(os.environ['P01_SHARED_GPU0_LOCK'],'"$P01_SHARED_GPU0_LOCK"')
  write(P/'code'/n,v)
 write(P/'code/audit_fix.patch',(R/'ops/audit_fix.patch').read_bytes())
 write(P/'code/correction.txt',(R/'ops/correction.txt').read_bytes())
 files=sorted(x for x in P.rglob('*') if x.is_file())
 for f in files:
  assert f.suffix in {'.tex','.csv','.gz','.pdf','.md','.json','.py','.sh','.patch','.txt'}
  with (gzip.open(f,'rb') if f.suffix=='.gz' else open(f,'rb'))as st:
   overlap=b''
   for data in iter(lambda:st.read(1048576),b''):
    data=overlap+data;overlap=data[-256:]
    assert not re.search(rb'GPU-[a-f0-9-]{15,}|/(root|Users|data01|home|dev/shm|tmp)/|BEGIN (RSA |OPENSSH )?PRIVATE KEY|ssh-(rsa|ed25519)',data),f.name
    if f.suffix not in ('.py','.sh','.patch','.txt'):
     assert all(x not in data for x in (b'input_ids',b'output_ids',b'prompt_text',b'user_messages',b'candidate_ids',b'gpu_uuid')),f.name
 write(P/'CHECKSUMS.sha256',''.join(f'{sha(x)}  {x.relative_to(P)}\n' for x in files))
 bundle=R/'P01_GPU0_Results.zip'
 tmp=P.parent/'package.part'
 with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6)as z:
  for p in files+[P/'CHECKSUMS.sha256']:z.write(p,p.relative_to(P.parent))
 dest=Path(tempfile.mkdtemp(prefix='recheck_',dir=R))
 with zipfile.ZipFile(tmp) as z:
  assert z.testzip() is None and len(set(z.namelist()))==len(files)+1
  z.extractall(dest)
 target=dest/'P01_GPU0_Results'
 subprocess.run(['sha256sum','--quiet','-c','CHECKSUMS.sha256'],cwd=target,check=True)
 subprocess.run([sys.executable,'-I','-B','recompute.py'],cwd=target,check=True)
 assert all(sha(target/x.relative_to(P))==sha(x)for x in files)
 if bundle.exists():assert sha(tmp)==sha(bundle)
 else:tmp.replace(bundle)
 assert not list(R.glob('deploy/*/out/*/*.divergence.json'))
 write(R/'ops/public_dir.txt',str(P)+'\n')
 write(R/'DONE.json',dict(verified=True,models=2,primary_pairs=192,formal=576,total=704,ar=64,spec=512,force=64,cal=64,gpu=0,only_gpu0=True,qualified=72,zip_sha256=sha(bundle),report=sha(P/'REPORT.md'),elapsed_s=time.time()-rd(R/'ops/started.json')['epoch']))
if __name__=='__main__':package()

