import os,sys,hashlib,shutil,json,subprocess,collections
from pathlib import Path
C=Path(__file__).resolve().parent
H=C.parent.parent/'gdn_mtp_component_selection_20261217_2025/main1'
out=C.parent/sys.argv[1];out.mkdir();s=out/'src'
dev=int(sys.argv[2]);fix,stage=sys.argv[3:5]
read=lambda f:json.loads(f.read_bytes())
def write(f,x):f.write_text(json.dumps(x))
def one(s,x,y):assert s.count(x)==1,x;return s.replace(x,y)
shutil.copytree(H/'src',s,ignore=shutil.ignore_patterns('__pycache__'))
for name in ['config.json','fit.json','selected.pt','folds.json','input-tokens.json','new-test.json','run.sh']:shutil.copy2(H/name,out/name)
for n in ['strict.py','numeric.py','coherent.py','align_attention.py']:
 if (C/n).exists():shutil.copy2(C/n,s/n)
fold=read(H/'folds.json');prior=read(H.parent/'rep1/old.json')
tw=['he-speed32-02','he-speed32-06']
ten=list(dict.fromkeys(k.split(':')[0] for k in prior))
long=['he-speed32-06','he-speed32-17','he-speed8-00','he-speed8-29']
diag=stage.startswith('diag')
ks=tw if diag else ten if stage=='short' else long
spec=['lean11','svip-plus'] if diag else ['fixed3','linear11','lean11']
old={}
for k in ks:
 for m in ['ar']+spec:
  v=prior.get(k+':lean11',{'first':64})
  old[k+':'+m]=dict(cap=max(64,v['first']+5) if diag or stage=='short' else 4096,positions=sorted(set([1]+prior.get(k+':'+m,{}).get('positions',[]))))
tasks={}
def task(name,keys,methods,rep=0):
 jobs=[[k,m] for j,k in enumerate(keys) for m in methods[(j+rep)%len(methods):]+methods[:(j+rep)%len(methods)]]
 tasks[name]=dict(band=fold[keys[0]]['group'],rep=rep,device=dev,keys=keys,mode='test',jobs=jobs,methods=methods,phase='ar' if methods==['ar'] else 'div' if diag else 'p0')
task('a',ks,['ar']);task('x',ks,spec)
write(out/'tasks.json',tasks);write(out/'old.json',old);write(out/'p0.json',dict(fix=fix,stage=stage,device=dev))
f=s/'online3.py';t=f.read_text()
if stage=='panel':
 tasks={};old={};spec=['fixed3','linear11','lean11']
 for rep in range(2):
  keys=[]
  for group in ('speed32','speed8'):
   for j in range(4):
    cell=sorted((k for k in fold if fold[k]['group']==group and fold[k]['fold']==j),key=lambda k:hashlib.sha256(('P0'+k).encode()).digest())
    assert len(cell)==8
    keys+=cell[rep^dev::2]
  assert len(keys)==32
  for group in ('speed32','speed8'):
   subset=[k for k in keys if fold[k]['group']==group]
   assert len(subset)==16
   print(group,rep,dev,collections.Counter(fold[k]['fold'] for k in subset))
  keys=sorted(keys,key=lambda k:(fold[k]['group']!='speed32',fold[k]['fold'],hashlib.sha256(('P0'+k).encode()).hexdigest()))
  for offset in range(0,32,8):
   suffix=str(rep)+'b'+str(offset//8)
   block=keys[offset:offset+8]
   task('a'+suffix,block,['ar'],rep)
   task('x'+suffix,block,spec[::1 if rep==0 else -1],rep)
  for k in keys:
   for m in ['ar']+spec:old[k+':'+m]=dict(cap=4096,positions=[])
 write(out/'tasks.json',tasks);write(out/'old.json',old)
if stage in ('short','long'):
 subset=ks[dev::2]
 tasks={};task('a',subset,['ar']);task('x',subset,spec)
 write(out/'tasks.json',tasks)
t=one(t,'    assert all(c[\'group\']==band for c in cases)','    assert set(taskcfg["keys"])<=set(read(Path(os.environ["ABL_PANEL"])/"folds.json"))')
t=one(t,'    result=request(engine,rid,ids,cap)',"""    cap=read(Path(os.environ['ABL_PANEL'])/'old.json')[key+':'+method]['cap']
    result=request(engine,rid,ids,cap)
    result['limit']=cap""")
t=one(t,'    assert jobs and len(cases)==',"""    bykey={q['key']:q for q in cases}
    jobs=[(bykey[k],m,args.repeat) for k,m in taskcfg['jobs']]
    methods=taskcfg['methods']
    assert jobs and len(cases)==""")
t=one(t,"methods_in(g) if phase in ('qualify','ar') else cfg['methods'][g]","methods")
t=one(t,"per_group={g:methods_in(g) for g in DATASETS}","per_group={g:methods for g in DATASETS}")
t=one(t,'port=37842','port=41842');t=one(t,'38490+','42490+')
t=one(t,'    manifest.update(protocol=',"    manifest.update(p0=read(Path(os.environ['ABL_PANEL'])/'p0.json'))\n    manifest.update(protocol=")
t=one(t,'def install():',f"""def setup_p0(ar):
    import strict
    strict.setup({fix!r},{diag},ar)
def install():""")
t=one(t,'    runner.install()\n    control={}','    runner.install()\n    setup_p0(False)\n    control={}')
assert t.count('        runner.install()\n')==2
t=t.replace('        runner.install()\n','        runner.install()\n        setup_p0(True)\n')
t=one(t,'    manifest.update(protocol=',"    manifest['limits']={c['key']:read(Path(os.environ['ABL_PANEL'])/'old.json')[c['key']+':'+m]['cap'] for c,m,r in jobs}\n    manifest.update(protocol=")
if diag:
 t=one(t,'        if profiling:\n            active["candidates"]','        if True:\n            active["candidates"]')
 t=one(t,"        if control.get('state'):\n            control['logits']=result.logits_output.next_token_logits.clone()",'''        import strict
        if active["key"].startswith("warm-"):return result
        snapshot,top1,ties=strict.inspect_logits(result.logits_output.next_token_logits)
        active.update(argmax=top1,ties=ties)
        if control.get('state'):
            control['tie_probe']=ties
            control['logits']=snapshot''')
 t=one(t,'        if active["key"].startswith("warm-") or not active["audit"]:\n            return result\n        logits=result.logits_output.next_token_logits','        logits=snapshot')
 t=one(t,'        if method=="dv":\n            if \'fork_dv\' in control:',"""        if not key.startswith('warm-'):record['cursor_in']=read_ring(worker,batch)
        if method=="dv":
            if 'fork_dv' in control:""")
 t=one(t,'            if edge_end is not None:',"""            if not key.startswith('warm-'):
                import strict
                n=int(out.accept_lens[0])
                record['real_ids']=out.next_token_ids.reshape(-1)[:n].tolist()
                strict.validate(record['candidates'],record['real_ids'],record['argmax'])
                record['cursor_out']=read_ring(worker,batch)
                record['state_sha']=state_hash(worker,batch) if record['cursor_in'][2] or len(records[req.rid])<3 else ''
            if edge_end is not None:""")
 u=s/'fork_live.py';x=u.read_text()
 x=one(x,"assert src in cfg['mr_refs']","assert src in ('lean11','svip-plus','linear11')")
 x=one(x,"prior.get('before')==len(tok)","len(tok) in prior['positions']")
 x=one(x,'check and (at_div or planned[0]==8)','False')
 x=one(x,"if method=='dv':control['fork_dv']", "if control.get('merge_test'):snap.cursors[2].fill_(1)\n                    if method=='dv':control['fork_dv']")
 x=one(x,"new=n if flush else wp+n","flush=flush or control.get('merge_test')\n                    new=n if flush else wp+n")
 x=x[:x.index('                if at_div:\n                    primary=')]+(C/'cross.inc').read_text()+x[x.index("                elif phase=='smoke':"):]
 u.write_text(x)
if fix in ('aligned','aligned2','nogdn','noreplay','nohead','noproj'):
 u=s/'attention.py'
 x=one(u.read_text(),"            verifier(q, k, v, keys, values, qo, kv, indices, scale, o_out=o, is_causal=True)","            from align_attention import forward\n            assert scale==0.0625\n            forward(q,k,v,o,keys,values,kv,indices,False)")
 u.write_text(x)
f.write_text(t)
for f in s.glob('*.py'):compile(f.read_text(),f.name,'exec')
shutil.copyfile(C/'test_probe.py',out/'test_probe.py')
shutil.copyfile(C/'build.py',out/'builder.py')
shutil.copyfile(C/'cross.inc',out/'cross.inc')
print(out,fix,stage,list(tasks))
