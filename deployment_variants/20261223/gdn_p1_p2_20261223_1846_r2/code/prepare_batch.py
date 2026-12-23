"""Create a private deployment without changing the 384 run or runtime."""
import os,sys,hashlib,json,csv,shutil,subprocess,array
from pathlib import Path
R=Path(__file__).resolve().parents[1]
os.chdir(R)
H=Path(os.environ['OLD'])
Q=R/'GDN_P1_P2_4090';sys.path.insert(0,str(Q))
from check_queue import preflight, ROOT
def rd(p):return json.loads(p.read_bytes())
def dump(p,x):
 p.parent.mkdir(parents=True,exist_ok=True)
 p.write_text(json.dumps(x,sort_keys=True,ensure_ascii=False)+'\n')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def ih(seq):return hashlib.sha256(array.array('I',seq)).hexdigest()
def sub(p,a,b):
 t=p.read_text();assert t.count(a)==1,(p,a);p.write_text(t.replace(a,b))
def deploy(w):
 src=w/'src'
 shutil.copyfile(R/'code/probes.py',src/'checkgpu384.py')
 shutil.copyfile(Q/'policy_reference.py',src/'policy_reference.py')
 f=src/'live.py'
 sub(f,"  self.cost=buf.new_tensor",'''  if 'p12_tau' in self.q:
   self.price=buf.new_tensor(self.q['p12_tau'],dtype=torch.float32)
  self.cost=buf.new_tensor''')
 sub(f,"  if self.mode=='linearTau11':","  if 'p12_tau' in self.q:\n   vals=marginal(p,m,self.price)\n  elif self.mode=='linearTau11':")
 with f.open('a') as z:z.write('\ndef marginal(p,m,price):\n return torch.nn.functional.pad((p[:,m:]-price).cumsum(1),(1,0))\n')
 sub(src/'reference.py',"    if name=='linearTau11':val=",'''    if 'p12_tau' in q:val=np.r_[np.float32(0.),np.cumsum(s[m:].astype(np.float32)-np.float32(q['p12_tau']),dtype=np.float32)]
    elif name=='linearTau11':val=''')
 # One signed scalar, same two where operations. Only terminal extension gets tagged.
 sub(src/'live.py',"  flags=switch(self.mode)", """  if 'p12_tau' in self.q and self.mode.endswith('11'):
   stop=torch.where(k==m,k+16,k)
   return torch.where(k<=m+1,stop,-1)
  flags=switch(self.mode)""")
 sub(src/'parity.py',"                    if got!=eager or got!=ref:","""                    assert got==eager
                    if got>15:
                        assert name.endswith('11') and got==m+16
                        got=eager=m+1
                    if got!=eager or got!=ref:""")
 f=src/'online3.py'
 sub(f,"        a=scalar(value)","""        a=scalar(value)
        if a>0:
            active['p12_extend']=a>15
            if a>15:
                assert a==m+16 and kind.endswith('11')
                a=m+1""")
 sub(f,"                active.setdefault('switch_checks',[]).append(ck)","""                if a>0:assert active['p12_extend']==(kind.endswith('11') and ck['kstar']==m)
                active.setdefault('switch_checks',[]).append(ck)""")
 sub(f,"    jobs=[(bykey[k],m,args.repeat) for k,m in taskcfg['jobs']]",'''    jobs=[(bykey[k],m,r) for k,m,r in taskcfg['jobs']]
    reps=sorted(set(r for c,m,r in jobs))
    assert len(jobs)==len(taskcfg['meta'])''')
 sub(f,"c['key']+':'+m:int", "c['key']+':'+m+':'+str(r):int")
 sub(f,"    if raw.exists() and not fn.exists():",'''    meta=read(Path(os.environ['Q4_JOBS']))[os.environ['TASK']]['meta'][key+':'+method+':'+str(rep)]
    if raw.exists() and not fn.exists():''')
 sub(f,'        return old\n    ids=tokens','''        assert old['assignment']==meta and old['job_id']==meta['job_id'] and old['phase']==os.environ['P12_PHASE'] and old['run_id']==os.environ['P12_RUN']
        assert old['protocol_sha']==os.environ['P12_DIGEST']
        return old
    ids=tokens''')
 sub(f,"    result['job_id']=read(Path(os.environ['Q4_JOBS']))[os.environ['TASK']]['job_ids'][key+':'+method]\n    result['run_id']=Path(os.environ['ABL_PANEL']).parent.name",'''    result.update(job_id=meta['job_id'],assignment=meta,phase=os.environ['P12_PHASE'],run_id=os.environ['P12_RUN'],protocol_sha=os.environ['P12_DIGEST'])''')
 sub(f,'port=47642+','port=48542+');sub(f,'str(47790+','str(48690+')
 for p in src.glob('*.py'):compile(p.read_bytes(),str(p),'exec')
 assert 'pivot=tl.where(top==-float("inf"),0.,top)' in (src/'align_attention.py').read_text()
def main():
 assert (R/'ops/weights_ok').exists()
 repo=R/'repo'; jobs,refs=preflight(repo)
 assert (repo/'BASE').read_text().strip()=='27afd4f5fc51670a1729f20b8588a81b88268aa7'
 curves=rd(repo/ROOT/'static_curves.json')['curves']
 cal=rd(repo/'results/gdn_mtp_v3_decision_audit_20261217_1031/methods.json')['calibration']
 ids=subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],text=True).split()
 assert len(set(ids))==2
 stamp={'base':(repo/'BASE').read_text().strip(),'run_id':R.name,'devices':ids,'conditional_margin_pct':-0.5,'models':{},'seed':446,'boot':10000,'phase_order':['P1','P2 if both lower > -0.5'],'env':subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,power.limit,clocks.max.sm,memory.total','--format=csv'],text=True)}
 maps={'P1':dict(A='linear11',B='linearTau11'),'P2':dict(FULL40='linearTau11',STATIC40='linearStatic11',NOEXT40='linear',NOLOCK40='linno')}
 for mod in ('9B','4B'):
  o=H/mod
  assert sha(repo/ROOT/'data'/(mod+'.sha256'))==sha(H/'checks'/(mod+'.sha256'))
  cfg=rd(o/'frozen.json')
  orig=rd(H/'checks'/(mod+'_binding.json'));assert orig['config']==sha(o/'frozen.json')
  assert orig['dim']==(4096 if mod=='9B' else 2560)
  stamp['models'][mod]={'source':sha(o/'checksums'),'weights':orig['weight_manifest'],'dim':orig['dim'],'mtp':[],'bindings':orig['binding']}
  tokens=rd(o/'input-tokens.json')
  for i in range(2):
   hist=o/'out'/('formal'+str(i))
   assert rd(hist/'manifest.json')['gpu_uuid']==ids[i]
   stamp['models'][mod]['mtp'].append(rd(hist/'mtp_check.json'))
  for (gpu,model,k),ref in refs.items():
   if model!=mod:continue
   ar=rd(o/'ref'/gpu/(k+'.json'))
   assert ar['method']=='ar' and ih(ar['ids'])==ref['output_sha256'] and ar['finish']['type']==ref['stop'] and ih(tokens[k]['input_ids'])==ar['input_sha256']==ref['input_sha256']
  for phase,mp in maps.items():
   w=R/'deploy'/phase/mod
   w.mkdir(parents=True)
   for n in ['src','ref']:shutil.copytree(o/n,w/n,ignore=shutil.ignore_patterns('__pycache__'))
   for n in ['execute.sh','input-tokens.json','new-test.json','folds.json']:shutil.copy2(o/n,w/n)
   deploy(w)
   c=rd(o/'frozen.json')
   for band in ['speed8','speed32']:
    for arm,name in mp.items():
     q=c['live'][band][name]
     assert q['heads']==cfg['live'][band]['linear11']['heads'] and q['feature']=='F1b' and not q['steps'] and q['schedule']==list(range(1,15))
     q['p12_tau']=cal[band]['slope'] if arm=='A' else .4
     if arm=='STATIC40':assert q['static']==curves[band]['survival']
     assert name not in c['v3'][band] and c['groups'][band].get('starts',{}).get(name,1)==1
    c['methods'][band]=list(mp.values())
   dump(w/'frozen.json',c);dump(w/'methods.json',mp)
   for i in range(2):
    origp=rd(o/'plans'/f'qual{i}.json')[f'qual{i}']
    for mode in ['formal','qual']:
     tag=mode+str(i)
     rows=[j for j in jobs[phase] if j['gpu']==str(i) and j['model']==mod]
     assert len(rows)==64
     band=origp['band'];wk=origp['warm'][band];assert wk not in {j['key']for j in jobs[phase]}
     named=mp.copy()
     if mode=='qual':
      named.update(fixed1='fixed1',fixed15='fixed15')
      rows=[dict(job_id='qual-'+phase+'-'+mod+'-'+str(i)+'-'+a,key=wk,arm=a,repeat='0')for a in named]
     e=[[j['key'],named[j['arm']],int(j['repeat'])]for j in rows]
     meta={k+':'+a+':'+str(r):j for (k,a,r),j in zip(e,rows,strict=True)}
     assert len(e)==len(meta)
     task=dict(device=i,band=band,mode='test',rep=0,keys=list(dict.fromkeys(k for k,a,r in e)),methods=list(named.values()),jobs=e,meta=meta,warm=origp['warm'])
     dump(w/'plans'/(tag+'.json'),{tag:task})
   files=sorted(p for p in w.rglob('*') if p.is_file())
   payload=''.join(sha(f)+'  '+str(f.relative_to(R))+'\n' for f in files)
   (w/'checksums').write_text(payload)
   for p in (w/'plans').glob('*.json'):p.with_suffix('.sha').write_text(hashlib.sha256((payload+sha(p)+R.name).encode()).hexdigest())
   print(phase,mod,len(files),sha(w/'checksums'))
 stamp['files']={str(p.relative_to(R)):sha(p) for path in (Q,repo,R/'deploy',R/'code') for p in sorted(path.rglob('*'))if p.is_file() and '__pycache__' not in str(p)}
 stamp['base_environment']=sha(Path((R/'ops/origin').read_text().strip())/'base.sh')
 dump(R/'manifest.private.json',stamp)
 (R/'ops/protocol').write_text(sha(R/'manifest.private.json')+'\n')
if __name__=='__main__':main()
