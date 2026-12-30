from design import *
import shutil
def adapt(w):
    f=w/'src/online3.py'
    assert sha(f)==ENGINE, 'Expected original audited r2 online3.py'
    s=f.read_text()
    def patch(a,b):
        nonlocal s
        assert s.count(a)==1,a
        s=s.replace(a,b)

    # Wait outside receipt timing. The supervisor never touches measured operations.
    patch('        e=sglang.Engine(server_args=parsed)', '''        from cohost import wait_idle
        wait_idle()
        e=sglang.Engine(server_args=parsed)''')
    patch('            receipt(e,c,m,rep,tokens,out,cap)', '''            wait_idle()
            receipt(e,c,m,rep,tokens,out,cap)''')
    patch('                request(e,f"early:{g}:warm-{g}', '''                wait_idle()
                request(e,f"early:{g}:warm-{g}''')
    patch('                request(e,f"early:{g}:warm-long-', '''                wait_idle()
                request(e,f"early:{g}:warm-long-''')
    shutil.copyfile(HERE/'cohost.py',f.with_name('cohost.py'))
    # Pin original TAU40 / linno graph, AR verification, scheduler and hardware.
    patch('    def ev(label,fn):','    dl=None\n    def ev(label,fn):')
    patch('        nonlocal segments,rules,spec','        nonlocal segments,rules,spec,dl')
    patch('        rules.warm()\n',"""        rules.warm()
        from dl_runtime import Policy
        dl=Policy(segments,rules,config,checking,os.environ['P12_PHASE'])
""")
    patch('        elif method.startswith("force") and method[5:].isdigit():',"""        elif dl is not None:
            k=dl.chain(group,method,active,ev,scalar,decision,piece)
        elif method.startswith("force") and method[5:].isdigit():""")
    patch("    if os.environ['ABL_MODE']=='m1formal':","    if method!='ar':")
    patch("ref=read(Path(os.environ['ABL_PANEL'])/'ref'/os.environ['DEVICE']/(key+'.json'))",
          "ref=read(out.parent/os.environ['CROSS_AR']/'requests'/refname)")
    patch("    assert all(r['graph'] and 1<=r","    assert method=='ar' or all(r['graph'] and 1<=r")
    patch("if method.startswith('svip-h') and method not in cfg['methods'][g]:continue",
          "if not any(z['group']==g and a==method for z,a,r in jobs):continue")
    patch("                method=next(m for m in methods if m in cfg['methods'][g])",
          "                method=next(a for z,a,r in jobs if z['group']==g)")
    patch("port=48542+","port=int(os.environ['DL_PORT'])+")
    patch("str(48690+","str(int(os.environ['DL_PORT'])+10+")
    # Keep candidate IDs on device until the request is over. Never publish raw IDs.
    patch('    trace=mode=="timeline"',"""    trace=mode=="timeline"
    dl_track=os.environ['P12_PHASE'] in ('cost','profile')""")
    patch('        if control.get(\'capture_tokens\'):',"""        if dl_track:active['dl_chain']=info.draft_token.detach().clone()
        if control.get('capture_tokens'):""")
    patch('                markers=log.pop("events")',"""                if dl_track:log['dl_chain']=log['dl_chain'].reshape(-1).tolist()
                markers=log.pop("events")""")
    compile(s,str(f),'exec');f.write_text(s)
    shutil.copyfile(HERE/'dl_runtime.py',f.with_name('dl_runtime.py'))
    v=w/'src/v3_segments.py';t=v.read_text()
    a='pieces=[(a,b) for a in range(M-1) for b in range(a+1,M)]'
    assert t.count(a)==1
    v.write_text(t.replace(a,'pieces=[(a,a+1) for a in range(M-1)]'))
    compile(v.read_text(),str(v),'exec')
def validate_cfg(cfg):
    assert cfg['cap']==15
    heads=None
    for g in BANDS.values():
        for key in (TAU,'linno'):
            q=cfg['live'][g][key]
            assert q['p12_tau']==.4 and q['feature']=='F1b' and not q.get('static') and not q['steps']
            assert q['schedule']==list(range(1,15)) and set(map(int,q['heads']))==set(range(1,15))
            for m in range(1,15):
                f=q['heads'][str(m)]
                (w,b),=f['layers']
                assert len(f['mu'])==len(f['sd'])==len(w)==m and min(f['sd'])>0
                assert len(b)==15 and all(len(r)==15 for r in w)
            if heads is None:heads=q['heads']
            assert q['heads']==heads,'Frozen TAU40 and linno disagree'
        cfg['methods'][g]=[TAU,'linno']
    return h(raw(heads))

