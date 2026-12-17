from pathlib import Path
import hashlib,json,os,shutil,difflib
D=Path(__file__).resolve().parent;root=D.parents[2];W=root/'run'/D.name
X=root/'run/gdn_mtp_v3_multiref_20261216_2140'
src=W/'src'
def patch(f,a,b):
 p=src/(f+'.py');s=p.read_text();assert s.count(a)==1,a
 p.write_text(s.replace(a,b))
for k,v in json.loads((X/'sources.json').read_bytes()).items():
 p=X/'src'/k;assert hashlib.sha256(p.read_bytes()).hexdigest()==v
 shutil.copyfile(p,src/k)
patch('live','self.q=cfg',"""self.tau=cfg['bounds'][g]['C4' if kind.startswith('c4') else 'risk']
  self.q=cfg""")
patch('live',"if self.mode.startswith('svip-'):return torch.where(s[0,-1,4]>self.bound,m,-1 if m<14 else 15)","""if self.mode.startswith('svip-'):
   target={'svip-plus':m+1,'svip-min2':max(2,m),'svip-min3':max(3,m)}.get(self.mode,m)
   return torch.where(s[0,-1,4]>self.bound,target,-1 if m<14 else 15)""")
patch('live','  vals=1+p.cumsum',"""  if self.mode=='risk':return torch.where(1-p[0,m-1]>self.tau,m,-1 if m<14 else 15)
  if self.mode in ('c4','c4no'):
   k=(p[0]>=self.tau).sum().clamp(m,15)
   return k if m==14 else torch.where(k<=m+int(self.mode=='c4'),k,-1)
  vals=1+p.cumsum""")
patch('live',"self.mode=='noadd'","self.mode in ('noadd','linno')")
patch('reference',"name=='noadd'","name in ('noadd','linno','c4no')")
patch('reference',"return (m if e[-1]>bound else", """target=m
        if name=='svip-plus':target=min(15,m+1)
        elif name=='svip-min2':target=max(2,m)
        elif name=='svip-min3':target=max(3,m)
        return (target if e[-1]>bound else""")
patch('reference','    val=1+np.cumsum',"""    if name in ('c4','c4no'):
        tau=c['bounds'][g]['C4']
        return locked(m,max(m,int(np.sum(s>=tau))),name),float(np.min(abs(s-tau))),s,[]
    if name=='risk':
        margin=1-s[m-1]-c['bounds'][g]['risk']
        return (m if margin>0 else (-1 if m<14 else 15)),abs(margin),s,[]
    val=1+np.cumsum""")
def o(a,b):patch('online3',a,b)
o("'linear','noadd')","'linear','noadd','linno','c4','c4no','risk')")
o('if suite in ("qualify","diagnose"):', 'if suite=="diagnose":')
o('if args.suite in ("qualify","diagnose") else Path','if args.suite=="diagnose" else Path')
o('for k in (1,2):','for k in range(1,16):')
o("['fixed1','force1','fixed2','force2']+ms","['force'+str(k) for k in range(1,16)]+ms")
o("if phase=='hi':return cfg['mr_hi']","if phase=='hi':return ms")
o("if phase=='div':return ['lean','v3']","if phase=='div':return ['lean','svip-tuned']")
o("if phase=='cost':return ['v3']","if phase=='cost':return ['v3']")
o('    manifest=dict(argv=argv',"""    if phase=='hi':
        jobs=[]
        for c in sorted(cases,key=lambda x:order(str(args.repeat)+phase+x['key'])):
            actual=set(task_cfg[c['key']].values())
            assert actual<=set(cfg['methods'][c['group']])
            for m in sorted(actual,key=lambda m:order(str(args.repeat)+c["key"]+m)):
                jobs.append((c,m,args.repeat))
    assert jobs and len(cases)==len({c['key']for c,m,r in jobs})
    manifest=dict(argv=argv""")
o('    plan,cases=case_list(root,args.suite,args.panel)',"""    plan,cases=case_list(root,args.suite,args.panel)
    taskcfg=read(Path(os.environ['ABL_PANEL'])/'tasks.json')[os.environ['TASK']]
    task_cfg=taskcfg.get('actual',{})
    band=taskcfg['band']
    assert all(c['group']==band for c in cases)""")
o("    manifest.update(schedule=", "    manifest.update(protocol=os.environ['AUDIT_HASH'],executions=[[c['key'],m,r] for c,m,r in jobs],schedule=")
o('        for g in DATASETS:\n            warm=read(root/"inputs"/f"{g}.json")["warm"][0]',"""        for g in [band]:
            warm=tokens[cases[0]['key']]""")
o("            for method in (cfg[\"methods\"][g] if phase in ('smoke','main','cost','div','swap','highref') else methods_in(g)):","            for method in (methods_in(g) if phase=='qualify' else cfg['methods'][g]):")
o("    if os.getenv('ABL_MODE') in ('smoke'", "    if os.getenv('ABL_MODE') in ('smoke'")
o("    if fn.exists():\n        old=read(fn)","    if fn.exists():\n        old=read(fn)\n        assert old['protocol']==os.environ['AUDIT_HASH'] and old['output_sha256']==ids_hash(old['ids'])")
o("    result.update(key=key,", "    result.update(protocol=os.environ['AUDIT_HASH'],key=key,")
o("    write(fn,result)","    write(fn,result)")
def f(a,b):patch('fork_live',a,b)
f("methods=cfg['mr_hi'] if phase=='highref' else cfg['pilot_main']","methods=cfg['pilot_main']")
f("cost=[32,256],highref=[8,64,256,1024]","cost=[64,1024],highref=[8,64,256,1024,1536,2048,3072,3840]")
f("    def order(label)","    protocol=os.environ['AUDIT_HASH']\n    def order(label)")
f("assert saved['prefix']==tag", "assert saved['protocol']==protocol and saved['source']==src and saved['plan']==planned and saved['key']==key\n                assert saved['prefix']==tag")
f("                doc=dict(source=src,","                doc=dict(protocol=protocol,source=src,")
f("for method in ['lean','double','v3','stride','stats','svip-tuned']:","for method in ['lean','svip-tuned','svip-plus','svip-min2','svip-min3','noadd']:")
f("if phase=='smoke':","if phase=='smoke':")
f("                    a=branch('fixed5');chain", """                    refs={r['method']:r for r in doc['rows']}
                    stop=refs['svip-tuned']['k']
                    for rule,depth in [('svip-plus',min(15,stop+1)),('svip-min2',max(2,stop)),('svip-min3',max(3,stop))]:
                        assert refs[rule]['k']==depth and refs[rule]['decisions']==refs['svip-tuned']['decisions']
                    a=branch('fixed5');chain""")
f("                    doc['rows']=[dict(primary", """                    doc['rows']=[dict(primary""")
f("                    for width in sorted({max(1,k-1),min(15,k+1),15}-{k}):", """                    for width in sorted({max(1,k-1),min(15,k+1),15,prior.get('peer',k)}-{k}):""")
f("                    primary=branch(src);k=primary['k'];base=primary['cand']", """                    primary=branch(src);k=primary['k'];base=primary['cand']
                    # Small, private diagnostic only. No tensors in public exports.
                    def sample(name):
                        saved=dict(temporal=snap.pool.mamba_cache.temporal[:,snap.slot].cpu(),
                            pages=snap.prefix_pages.cpu(),seed=anchor.cpu(),logits=control.pop('audit_logits'))
                        torch.save(saved,fn.with_suffix('.'+name+'.pt'))
                    sample('native')""")
f("                        best=logits.float().topk(2,dim=-1)","                        if at_div:control['audit_logits']=logits.cpu()\n                        best=logits.float().topk(2,dim=-1)")
f("temporal=snap.pool.mamba_cache.temporal[:,snap.slot].cpu(),","temporal=snap.state[len(snap.pool.mamba_cache.conv)][1].cpu(),")
f("                            pages=snap.prefix_pages.cpu(),seed=anchor.cpu(),logits=control.pop('audit_logits'))","""                            pages=snap.prefix_pages.cpu(),seed=anchor.cpu(),logits=control.pop('audit_logits'),
                            active=[v.cpu() for _,v in snap.state[:len(snap.pool.mamba_cache.conv)+7]],
                            recent=[buf[snap.prefix_pages[-128:].long()].cpu() for buf in snap.kv_buffers])""")
f("                        doc['rows'].append(dict(other,kind='width'))","                        sample('w'+str(width))\n                        doc['rows'].append(dict(other,kind='width'))")
# CPU and GPU run-time entropy tests on each checked action without inspecting future tokens.
o("    def piece(a,b,keep):","    def piece(a,b,keep):")
delta=[]
for p in sorted(src.glob('*.py')):
 compile(p.read_text(),p.name,'exec')
 a=(X/'src'/p.name).read_text();b=p.read_text()
 if a!=b:delta.extend(difflib.unified_diff(a.splitlines(True),b.splitlines(True),'a/src/'+p.name,'b/src/'+p.name))
(D/'implementation.patch').write_text(''.join(delta))
