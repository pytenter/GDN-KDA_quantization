"""Based on GDN_Formal_4090/runtime/code/build.py, 8cee6ed. Operates on a private copy only."""
import os,shutil,hashlib
from pathlib import Path
R=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def patch(f,old,new):
 t=f.read_text();assert t.count(old)==1,(f,old);f.write_text(t.replace(old,new))
def adapt(w,m):
 f=w/'src/online3.py'
 dim=4096 if m=='9B' else 2560
 assert sha(f)=='14e6a7badd0090a9ef9c70ef4d2e93048ef540fb24e682f3bd51ad27d68c9ea1'
 patch(f,'        spec=None\n',f"""        assert segments.carry.shape==(1,{dim}) and segments.carry.dtype==torch.bfloat16
        spec=Predictor.load(config['paper'],segments,Path(os.environ['ABL_PANEL']))
        write(root/'classifier.json',dict(**config['paper'],carry_dim=segments.carry.shape[-1],start=2,graph=True))
""")
 patch(f,'verify384(segments,rules,config,root)',"verify384(segments,rules,dict(config,methods={g:['linearTau11'] for g in config['methods']}),root)")
 patch(f,'    if os.environ[\'ABL_MODE\']==\'m1formal\':',"    if method!='ar':")
 patch(f,"ref=read(Path(os.environ['ABL_PANEL'])/'ref'/os.environ['DEVICE']/(key+'.json'))","ref=read(out.parent/(os.environ['CROSS_AR'])/'requests'/refname)")
 patch(f,'    assert all(r[\'graph\'] and 1<=r','    assert method=="ar" or all(r[\'graph\'] and 1<=r')
 patch(f,'                method=next(m for m in methods if m in cfg[\'methods\'][g])',"""                method='ar' if args.suite=='ar' else next(m for m in methods if m in cfg['methods'][g])""")
 patch(f,'    tokens=read(root/"input-tokens.json" if args.suite=="diagnose" else Path(os.environ["ABL_PANEL"])/"input-tokens.json")',"""    tokens=read(Path(os.environ['ABL_PANEL'])/'input-tokens.json')
    from turn2 import Turn
    turn=Turn(tokens,out,taskcfg)
    for c in cases:
        if c.get('turn')==2 and args.suite!='ar':turn.prepare(c)""")
 patch(f,'        for c,m,rep in jobs:\n            receipt(e,c,m,rep,tokens,out,cap)',"""        for c,m,rep in jobs:
            if c.get('turn')==2 and m=='ar':turn.prepare(c)
            receipt(e,c,m,rep,tokens,out,cap)""")
 patch(f,'    result.update(job_id=meta',"""    result['history_sha256']=case.get('history_sha256','')
    result.update(job_id=meta""")
 patch(f,"        assert old['protocol_sha']==os.environ['P12_DIGEST']","""        assert old['protocol_sha']==os.environ['P12_DIGEST'] and old['history_sha256']==case.get('history_sha256','')""")
 patch(f,'    if (out/"manifest.json").exists():',"""    manifest['cases']=[dict(key=c['key'],group=c['group'],input_sha256=c['input_sha256'] if c.get('turn')!=2 else 'see-bound-turn2-receipt') for c in cases]
    if (out/"manifest.json").exists():""")
 shutil.copyfile(R/'turn2.py',w/'src/turn2.py')
 patch(f,"if method.startswith('svip-h') and method not in cfg['methods'][g]","if method!='ar' and method not in cfg['methods'][g]")
 assert "marginal(p,m,self.price)" in (w/'src/live.py').read_text()
 assert "q['p12_tau']" in (w/'src/reference.py').read_text()
 from native_patch import attach
 attach(f,patch)
 if True:
  # Every segmented arm in this campaign advances by one step. Do not
  # touch the native fixed graphs or the target and extend width sets.
  v=w/'src/v3_segments.py'
  patch(v,'pieces=[(a,b) for a in range(M-1) for b in range(a+1,M)]',
          'pieces=[(a,a+1) for a in range(M-1)]')
  compile(v.read_bytes(),str(v),'exec')
 # Bind the task's own single-output graphs in addition to the native controls.
 patch(f,'    def ev(label,fn):',"""    dl=None
    route={}
    def ev(label,fn):""")
 patch(f,'        nonlocal segments,rules,spec','        nonlocal segments,rules,spec,dl')
 patch(f,'        rules.warm()\n',"""        rules.warm()
        from controller104 import Policy as DLPolicy
        plan=read(Path(os.environ['Q4_JOBS']))[os.environ['TASK']]
        route.update(plan['route'])
        if route:
            cf=None
            if any(a.endswith('_cf') for a,t in route.values()):
                cf=read(Path(os.environ['DL_P1_CACHE']))['cf'][plan['fold']]['heads']
            dl=DLPolicy(segments,config,list(route.values()),cf,checking)
        write(root/'dl-dispatch.json',dict(route=route,fold=plan['fold'],graphs=len(dl.graphs) if dl else 0))
""")
 patch(f,'        elif method.startswith("force") and method[5:].isdigit():',"""        elif method in route:
            arm,tau=route[method]
            k=dl.chain(arm,tau,active,ev,scalar,piece)
        elif method.startswith("force") and method[5:].isdigit():""")
 patch(f,'    trace=mode=="timeline"',"""    trace=mode=="timeline"
    dl_track=os.environ['P12_PHASE']=='06_cost'""")
 patch(f,"        if control.get('capture_tokens'):", """        if dl_track:active['dl_chain']=info.draft_token.detach().clone()
        if control.get('capture_tokens'):""")
 patch(f,'                markers=log.pop("events")',"""                if dl_track:log['dl_chain']=log['dl_chain'].reshape(-1).tolist()
                markers=log.pop("events")""")
 patch(f,"if method not in ('ar','owo','ucbspec','ucb4') and method not in cfg['methods'][g]:continue",
         "if not any(z['group']==g and a==method for z,a,r in jobs):continue")
 patch(f,"method='ar' if args.suite=='ar' else next(m for m in methods if m in cfg['methods'][g])","method=next(a for z,a,r in jobs if z['group']==g)")
 patch(f,'gpu.name==archive["gpu"]', 'gpu.name=="NVIDIA GeForce RTX 4090"')
 patch(f,'port=48542+',"port=int(os.environ['DL_PORT'])+")
 patch(f,'str(48690+',"str(int(os.environ['DL_PORT'])+10+")
 patch(f,'    argv=runner.flags(', """    if os.environ['P12_PHASE']=='08_quality':
        assert capacity>=8192 and int(os.environ['Q4_LIMIT'])==2048
        capacity=8192
    argv=runner.flags(""")
 patch(f,'warm["input_ids"],16)','warm["input_ids"][:4096] if os.environ["P12_PHASE"]=="08_quality" else warm["input_ids"],16)')
 # Schedule is already explicit. No legacy mr_refs or hardcoded policies.
 text=f.read_text()
 lo=text.index('    def methods_in(g):'); hi=text.index('    bykey=',lo)
 text=text[:lo]+'    ring=2*(M+1)\n'+text[hi:]
 compile(text,str(f),'exec');f.write_text(text)
 shutil.copyfile(R/'controller104.py',f.with_name('controller104.py'))

