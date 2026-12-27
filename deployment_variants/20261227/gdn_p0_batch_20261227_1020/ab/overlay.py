import shutil,hashlib,os
from pathlib import Path
HERE=Path(__file__).resolve().parent
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def patch(f,old,new):
 t=f.read_text();assert t.count(old)==1,(f,old);f.write_text(t.replace(old,new))
def adapt(w,m):
 f=w/'src/online3.py'
 dim=4096 if m=='9B' else 2560
 assert sha(f)=='14e6a7badd0090a9ef9c70ef4d2e93048ef540fb24e682f3bd51ad27d68c9ea1'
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
 shutil.copyfile(HERE/'turn2.py',w/'src/turn2.py')
 patch(f,"if method.startswith('svip-h') and method not in cfg['methods'][g]","if method!='ar' and method not in cfg['methods'][g]")
 assert "marginal(p,m,self.price)" in (w/'src/live.py').read_text()
 assert "q['p12_tau']" in (w/'src/reference.py').read_text()

 if os.getenv('GDN_COMPACT','1')=='1':
  # Every segmented arm in this campaign advances by one step. Do not
  # touch the native fixed graphs or the target and extend width sets.
  v=w/'src/v3_segments.py'
  patch(v,'pieces=[(a,b) for a in range(M-1) for b in range(a+1,M)]',
          'pieces=[(a,a+1) for a in range(M-1)]')
  compile(v.read_bytes(),str(v),'exec')
 for p in ['hibana.py','route_p0.py','snap_aligned.py']:
  shutil.copyfile(HERE/p,f.with_name(p))
 patch(f,'from hibana_feedback import HibanaFeedback','from hibana import HibanaFeedback,depth as h_depth')
 patch(f,'with_name("hibana_feedback.py")','with_name("hibana.py")')
 patch(f,'    return max(range(3,maximum+1),key=lambda k:sum(q**j for j in range(k+1))/(1+c*(k-1)))','    raise RuntimeError("legacy policy disabled")')
 patch(f,'from plan import write',"""from plan import write
import route_p0
from route_p0 import DIAG, SNAP
assert os.environ['CUDA_VISIBLE_DEVICES']==os.environ['MOTIVATION_GPU']==os.environ['EXT_GPU_UUID']
if os.environ['P0_SITE']=='local':assert os.environ['DEVICE']=='0' and not SNAP""")
 patch(f,'    native_init=eagle.EAGLEWorkerV2.init_cuda_graphs','    route_p0.install()\n    native_init=eagle.EAGLEWorkerV2.init_cuda_graphs')
 patch(f,'        native_init(self)\n','''        native_init(self)
        write(root/"dispatch_p0.json",route_p0.proof())
''')
 patch(f,'                n=scalar(accepted[0])','                record["feedback_read"]=1\n                n=scalar(accepted[0])')
 patch(f,'            dep=hibana(h.q,config["groups"][group]["utility"]["hibana_slope"],maximum)',"""            c=config['p0_hibana_c']
            t0=perf_counter_ns()
            dep=h_depth(h.q,c)
            record.update(pick_ns=perf_counter_ns()-t0,hq=h.q,ht=h.t,hlast=h.last,hc=c)
            record['actions'].append(dep)""")
 patch(f,"method='ar' if args.suite=='ar' else next(m for m in methods if m in cfg['methods'][g])","method='ar' if args.suite=='ar' else next(a for z,a,r in jobs if z['group']==g)")
 patch(f,"if method!='ar' and method not in cfg['methods'][g]:continue","if not any(z['group']==g and a==method for z,a,r in jobs):continue")
 patch(f,'        guard_ring(worker,batch)\n        ring0=read_ring(worker,batch) if checking else None',"""        if not SNAP:guard_ring(worker,batch)
        ring0=read_ring(worker,batch) if (checking or DIAG) and not SNAP else None""")
 patch(f,'        if checking:\n            active["candidates"]','        if checking or DIAG:\n            active["candidates"]')
 patch(f,'            if checking:\n                import strict\n                n=int(out.accept_lens[0])','''            if DIAG:
                record.update(route_p0.times(used+1))
                if not SNAP:record.update(ring_before=ring0,ring_after=read_ring(worker,batch))
            if checking:
                import strict
                n=int(out.accept_lens[0])''')
 patch(f,'                after=read_ring(worker,batch)','                after=None if SNAP else read_ring(worker,batch)')
 s=f.read_text()
 a=s.index('                w,base,fold=ring0')
 b=s.index('            record["forward_wall_ns"]',a)
 patch(f,s[a:b],'''                if SNAP:
                    record.update(raw_emitted=emitted)
                else:
'''+''.join('    '+v for v in s[a:b].splitlines(keepends=True)))
 assert f.read_text().count('else "B-Replay"')==2
 f.write_text(f.read_text().replace('else "B-Replay"','else ("B-Snapshot" if SNAP else "B-Replay")'))
 patch(f,'        argv[argv.index("--linear-replayssm-cache-len")+1]=str(2*(M+1))','''        if SNAP:
            assert "--enable-linear-replayssm-spec" not in argv and "--enable-linear-replayssm" not in argv
        else:argv[argv.index("--linear-replayssm-cache-len")+1]=str(2*(M+1))''')
 patch(f,'        assert physical["ring_length"]==ring and physical["state_kv_dtype"]=="torch.bfloat16"','''        assert physical["state_kv_dtype"]=="torch.bfloat16"
        if args.suite!="ar":
            assert physical["snapshot"]==SNAP and physical["periodic_replay"]==(not SNAP)
            if SNAP:assert physical["buffers"]["intermediate_ssm"]["dtype"]=="torch.float32"
            else:assert physical["ring_length"]==32
        else:assert not SNAP and physical["ring_length"]==32''')
 patch(f,'natural_stop=os.getenv("ABL_MODE")!="stress",seed=1,ring=ring','natural_stop=True,seed=1,ring=None if SNAP else ring,p0_backend=os.environ["P0_BACKEND"]')
 patch(f,"capacity,capacity+32,4096)","capacity,capacity+32,1024)")
 patch(f,'port=48542+', 'port=int(os.environ["P0_PORT"])+')
 patch(f,'str(48690+', 'str(int(os.environ["P0_PORT"])+10+')
 compile(f.read_bytes(),str(f),'exec')
