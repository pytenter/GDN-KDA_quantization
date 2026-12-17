from common import *
s=(R/'src/fork_live.py').read_text()
s=s.replace("    orders=read(folder/'orders.json')","""    old=read(folder.parent/'old.json')
    marked={};epoch=os.environ['TASK'];dev=int(os.environ['DEVICE'])
    methods=cfg['mr_hi'] if phase=='highref' else cfg['pilot_main']
    reps=2 if phase=='highref' else 3
    positions=dict(smoke=[8,32,64],main=[8,32,64,128,256,512,1024,2048],swap=[8,32,64,128,256,512,1024,2048],cost=[32,256],highref=[8,64,256,1024])
    def order(label):return sha256(('446|'+label).encode()).digest()""")
s=s.replace("assert src=='v3'","assert src in cfg['mr_refs']")
s=s[:s.index("        turns=")]+'''        prior=old.get(key+':'+src,{})
        planned=[p for p in positions.get(phase,[]) if p<=len(tok) and (rid,p) not in marked]
        for p in planned:marked[rid,p]=len(tok)
        at_div=phase=='div' and prior.get('before')==len(tok)
        check=phase=='smoke' or at_div
        fn=root/'cross'/f'{g}-{key}-{src}-{len(tok)}.json'
        if (planned or at_div) and not any(v in (248044,248046) for v in tok) and len(tok)+16<=4096:
'''+s[s.index('            tag=ids_hash'):]
s=s.replace("phase=='state' and turn==1","check and (at_div or planned[0]==8)")
s=s.replace("doc=dict(key=key","doc=dict(source=src,run=root.parent.parent.name,device=dev,epoch=epoch,plan=planned,origin=src,seed_hash=digest(anchor),prefix_pages=digest(snap.prefix_pages),state=state_hash(worker,batch),key=key")
s=s.replace("control['events']=events;control['state']=phase=='state';control['force']=force","control['events']=events;control['state']=check;control['force']=force;control['capture_tokens']=True")
s=s.replace("control['force']=None","control['force']=None;control['capture_tokens']=False")
s=s.replace("                    if phase=='state':","""                    rec.update(cand=control.pop('mr_tokens').reshape(-1).tolist(),reads=(0 if variant in ('plain','segment','device') else len(log['actions'])))
                    assert len(rec['cand'])==w and rec['cand'][0]==tok[-1] and rec['cand'][1:n]==out[:-1]
                    if check:""")
s=s.replace("                        pages=snap.suffix_pages[:n]","""                        best=logits.float().topk(2,dim=-1)
                        rec.update(top2=best.indices.tolist(),scores=best.values.tolist(),margin=(best.values[:,0]-best.values[:,1]).tolist(),first_reject=n if n<w else 0,bonus=out[-1])
                        pages=snap.suffix_pages[:n]""")
s=s.replace("                if phase=='state':","""                if at_div:
                    primary=branch(src);k=primary['k'];base=primary['cand']
                    assert len(tok)==prior['before'] and k==prior['k'] and primary['output'][:len(prior['ref'])]==prior['ref']
                    twin=branch(src,force=base)
                    for field in ('output','logits','ring','next_seed','checkpoint','target_kv','draft_kv','page_hash','n','cand'):
                        assert primary[field]==twin[field],(key,src,field)
                    doc['rows']=[dict(primary,kind='source'),dict(twin,kind='repeat',repeat_equal=True)]
                    for width in sorted({max(1,k-1),min(15,k+1),15}-{k}):
                        chain=branch('fixed'+str(width))['cand']
                        chain[:min(k,width)+1]=base[:min(k,width)+1]
                        other=branch('fixed'+str(width),force=chain)
                        doc['rows'].append(dict(other,kind='width'))
                    doc['divergence']=prior
                elif phase=='smoke':""")
s=s.replace("for method in ['lean','double','v3','svip-rule']:","for method in methods:").replace("                    a=branch('fixed5');chain=", "                    a=branch('fixed5');chain=")
s=s.replace("                elif phase=='fork':\n                    for i,order in enumerate(orders[f'fork:{key}:{turn}']):\n                        for j,method in enumerate(order):","""                elif phase in ('main','swap','highref'):
                    for i in range(reps):
                        sequence=sorted(methods,key=lambda a:order(f'{epoch}|{rid}|{turn}|{i}|{a}'))
                        for j,method in enumerate(sequence):""").replace("len(doc['rows'])==30","len(doc['rows'])==reps*len(methods)").replace("for method in cfg['pilot_main']:","for method in methods:").replace("for name in ['k','n','output','actions','ring']","for name in ['k','n','output','actions','ring','cand']")
s=s.replace("+(['generic'] if method=='lean' else [])","").replace("['k','n','output','ring']+","['k','n','output','ring','cand']+")
s=s[:s.index("                    for i in range(3):\n                        for method in sorted(cfg")] + s[s.index('                snap.restore();snap.check()'):]
s=s.replace("                doc['finished']=True","""                assert digest(seeds[rid])==doc['seed_hash'] and state_hash(worker,batch)==doc['state']
                doc['finished']=True""")
(M/'fork_live.py').write_text(''.join(l for l in s.splitlines(True) if not l.startswith('    extra=')))
