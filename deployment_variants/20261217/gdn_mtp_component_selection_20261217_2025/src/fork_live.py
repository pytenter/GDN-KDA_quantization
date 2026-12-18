"""Synchronous single-step branches. No scheduler changes in complementary free runs."""
import os
from copy import copy
from hashlib import sha256
from time import perf_counter_ns
from pathlib import Path
from prepare import ids_hash,read
from plan import write
import attention
from paired_deep import Snapshot

def attach(eagle,torch,root,control,forward,seeds,depths,cfg,guard,state_hash):
    phase=os.environ['ABL_MODE']
    folder=Path(os.environ['ABL_PANEL'])
    old=read(folder/'old.json')
    marked={};epoch=os.environ['TASK'];dev=int(os.environ['DEVICE'])
    methods=cfg['methods'][read(folder/'tasks.json')[os.environ['TASK']]['band']]
    reps=2 if phase=='highref' else 3
    positions=dict(smoke=[8,32,64],main=[8,32,64,128,256,512,1024,2048],swap=[8,32,64,128,256,512,1024,2048],cost=[64,1024],highref=[8,64,256,1024,1536,2048,3072,3840])
    protocol=os.environ['AUDIT_HASH']
    def order(label):return sha256(('446|'+label).encode()).digest()
    from paper import update
    issued={};counts={};history={}
    (root/'cross').mkdir(exist_ok=True)
    def clone(x):
        y=copy(x)
        for name,v in vars(x).items():
            if torch.is_tensor(v):setattr(y,name,v.clone())
        return y
    def digest(*ts):
        h=sha256()
        for t in ts:h.update(t.contiguous().reshape(-1).view(torch.uint8).cpu().numpy())
        return h.hexdigest()
    def run(worker,batch,*args,**kw):
        if len(batch.reqs)!=1 or not batch.forward_mode.is_decode():return forward(worker,batch,*args,**kw)
        req=batch.reqs[0];rid=req.rid
        if not rid.startswith('early:') or ':warm-' in rid:return forward(worker,batch,*args,**kw)
        _,g,key,src,rep=rid.split(':');assert src in cfg['mr_refs']
        turn=counts.get(rid,0);counts[rid]=turn+1
        prefix=int(batch.seq_lens[0]);tok=issued.setdefault(rid,[int(batch.spec_info.bonus_tokens[0])])
        assert len(tok)==prefix-len(req.origin_input_ids)+1 and tok[-1]==int(batch.spec_info.bonus_tokens[0])
        prior=old.get(key+':'+src,{})
        planned=[p for p in positions.get(phase,[]) if p<=len(tok) and (rid,p) not in marked]
        for p in planned:marked[rid,p]=len(tok)
        at_div=phase=='div' and prior.get('before')==len(tok)
        check=phase=='smoke' or at_div
        fn=root/'cross'/f'{g}-{key}-{src}-{len(tok)}.json'
        if (planned or at_div) and not any(v in (248044,248046) for v in tok) and len(tok)+16<=4096:
            tag=ids_hash(list(req.origin_input_ids)+tok)
            if fn.exists():
                saved=read(fn)
                assert saved['protocol']==protocol and saved['source']==src and saved['plan']==planned and saved['key']==key
                assert saved['prefix']==tag and saved['finished'] and saved['config']==methods
            else:
                guard(worker,batch)
                snap=Snapshot(torch,worker,batch,prefix,attention.LAYERS,control['extend'][4]['layer'],check and (at_div or planned[0]==8),16,32)
                anchor=seeds[rid].clone()
                frozen=clone(batch);frozen.spec_info=clone(batch.spec_info)
                doc=dict(protocol=protocol,source=src,run=root.parent.parent.name,device=dev,epoch=epoch,plan=planned,origin=src,seed_hash=digest(anchor),prefix_pages=digest(snap.prefix_pages),state=state_hash(worker,batch),key=key,group=g,turn=turn,position=prefix,generated=len(tok),prefix=tag,snapshot=snap.sha256,
                         prefix_kv=snap.full_sha256,ring0=snap.initial_ring,slot=snap.slot,rows=[],config=methods)
                doc['dv_state']=history.get(rid,(.6,None))
                def branch(method,variant='online',prior=None,events=False,force=None):
                    b=clone(frozen);b.spec_info=clone(frozen.spec_info);b.reqs=[copy(req)]
                    branch_id=f'early:{g}:fork-{key}:{method}:0';b.reqs[0].rid=branch_id
                    seeds[branch_id]=anchor.clone()
                    control['apply'](worker,15);snap.restore()
                    if method=='dv':control['fork_dv']=doc['dv_state']
                    control['probe']=dict(type=variant,k=prior['k'],moves=dict(zip(prior['decisions'],prior['actions']))) if prior else {}
                    control['events']=events;control['state']=check;control['force']=force;control['capture_tokens']=True
                    torch.cuda.synchronize();start=perf_counter_ns()
                    result=forward(worker,b,*args,**kw)
                    torch.cuda.synchronize();ns=perf_counter_ns()-start
                    control.pop('fork_dv',None)
                    control['events']=False;control['probe']={};control['state']=False;control['force']=None;control['capture_tokens']=False
                    log=result.early_record;n=int(result.accept_lens[0]);out=result.next_token_ids.reshape(-1)[:n].tolist()
                    k=log['k'];w=k+1
                    assert log['verify_width']==w and int(result.new_seq_lens[0])==prefix+n and 1<=n<=w and log['graph']
                    assert worker.draft_worker.cuda_graph_runner_for_draft_extend.captured_req_width==w
                    for bound in (control['extend'][w],control['targets'][w]):
                        assert bound['qo'].tolist()==[0,w] and bound['kv'].tolist()==[0,prefix]
                        assert torch.equal(bound['indices'][:prefix],snap.prefix_pages)
                    wp,base,flush=snap.initial_ring
                    new=n if flush else wp+n
                    assert snap.ring()==(new,(base+wp)%32 if flush else base,int(new+2*w>32))
                    rec=dict(method=method,variant=variant,k=k,n=n,wall_ns=ns,output=out,ring=snap.ring(),events=events,
                             **{x:log[x] for x in ('decisions','actions','bursts','sync_ns','verify_width','graph','switch_ns')})
                    if events:
                        rec['stages']=[(tag,ev.elapsed_time(end))for tag,ev,end in log['events']]
                    rec.update(cand=control.pop('mr_tokens').reshape(-1).tolist(),reads=(0 if variant in ('plain','segment','device') else len(log['actions'])))
                    assert len(rec['cand'])==w and rec['cand'][0]==tok[-1] and rec['cand'][1:n]==out[:-1]
                    if check:
                        logits=control.pop('logits');cand=control.pop('candidates').flatten().tolist();pos=control.pop('positions').flatten().tolist()
                        assert pos==list(range(prefix,prefix+w)) and cand[0]==tok[-1]
                        top=logits.argmax(-1).tolist()
                        assert out==top[:n] and cand[1:n]==out[:-1] and (n==w or top[n-1]!=cand[n])
                        if at_div:control['audit_logits']=logits.cpu()
                        best=logits.float().topk(2,dim=-1)
                        rec.update(top2=best.indices.tolist(),scores=best.values.tolist(),margin=(best.values[:,0]-best.values[:,1]).tolist(),first_reject=n if n<w else 0,bonus=out[-1])
                        pages=snap.suffix_pages[:n]
                        rec.update(candidates=cand,positions=pos,top=top,logits=digest(logits),valid_logits=digest(logits[:n]),
                                   checkpoint=state_hash(worker,b),next_seed=digest(seeds[branch_id]) if branch_id in seeds else '',
                                   page_hash=digest(snap.prefix_pages,pages),target_kv=digest(*(x[pages] for x in snap.kv_buffers[:16])),
                                   draft_kv=digest(*(x[pages] for x in snap.kv_buffers[16:])))
                    seeds.pop(branch_id,None);depths.pop(branch_id,None)
                    return rec
                if at_div:
                    primary=branch(src);k=primary['k'];base=primary['cand']
                    # Small, private diagnostic only. No tensors in public exports.
                    def sample(name):
                        saved=dict(temporal=snap.state[len(snap.pool.mamba_cache.conv)][1].cpu(),
                            pages=snap.prefix_pages.cpu(),seed=anchor.cpu(),logits=control.pop('audit_logits'),
                            active=[v.cpu() for _,v in snap.state[:len(snap.pool.mamba_cache.conv)+7]],
                            recent=[buf[snap.prefix_pages[-128:].long()].cpu() for buf in snap.kv_buffers])
                        torch.save(saved,fn.with_suffix('.'+name+'.pt'))
                    sample('native')
                    assert len(tok)==prior['before'] and k==prior['k'] and primary['output'][:len(prior['ref'])]==prior['ref']
                    twin=branch(src,force=base)
                    for field in ('output','logits','ring','next_seed','checkpoint','target_kv','draft_kv','page_hash','n','cand'):
                        assert primary[field]==twin[field],(key,src,field)
                    doc['rows']=[dict(primary,kind='source'),dict(twin,kind='repeat',repeat_equal=True)]
                    for width in sorted({max(1,k-1),min(15,k+1),15,prior.get('peer',k)}-{k}):
                        chain=branch('fixed'+str(width))['cand']
                        chain[:min(k,width)+1]=base[:min(k,width)+1]
                        other=branch('fixed'+str(width),force=chain)
                        sample('w'+str(width))
                        doc['rows'].append(dict(other,kind='width'))
                    doc['divergence']=prior
                elif phase=='smoke':
                    # Use real target logits to construct an accepted chain and perturb rejected suffixes.
                    def compare(a,b,fields):
                        for f in fields:assert a[f]==b[f],(key,turn,f,a[f],b[f])
                    fields='k n output ring valid_logits checkpoint next_seed page_hash target_kv draft_kv'.split()
                    for method in methods:
                        a=branch(method);b=branch(method)
                        compare(a,b,fields+['logits','candidates','actions'])
                        doc['rows'].append(dict(a,repeat_equal=True))
                    refs={r['method']:r for r in doc['rows']}
                    stop=refs['svip-tuned']['k']
                    for rule,depth in [('svip-plus',min(15,stop+1))]:
                        assert refs[rule]['k']==depth and refs[rule]['decisions']==refs['svip-tuned']['decisions']
                    a=branch('fixed5');chain=a['candidates'][:]
                    for _ in range(6):
                        if a['n']==6:break
                        chain[a['n']]=a['output'][-1]
                        a=branch('fixed5',force=chain)
                    assert a['n']==6
                    for j in (0,2,5):
                        bad=chain[:]
                        if j<5:bad[j+1]=(bad[j+1]+1)%100000
                        a=branch('fixed5',force=bad)
                        assert a['n']==j+1
                        bad[-1]=(bad[-1]+2)%100000 if j<5 else bad[-1]
                        b=branch('fixed5',force=bad)
                        compare(a,b,fields)
                        doc['rows'].append(dict(a,forced_accepted=j,rollback_equal=True))
                elif phase in ('main','swap','highref'):
                    for i in range(reps):
                        sequence=sorted(methods,key=lambda a:order(f'{epoch}|{rid}|{turn}|{i}|{a}'))
                        for j,method in enumerate(sequence):
                            rec=branch(method);doc['rows'].append(dict(rec,repeat=i,order=j))
                    assert len(doc['rows'])==reps*len(methods)
                    for method in methods:
                        a=[x for x in doc['rows'] if x['method']==method]
                        for x in a[1:]:
                            for name in ['k','n','output','actions','ring','cand']:assert a[0][name]==x[name],(method,name)
                else:
                    for method in [x for x in methods if not x.startswith('fixed')]:
                        a=branch(method)
                        modes=['plain','segment','empty','device','online']
                        for i in range(4):
                            for variant in sorted(modes,key=lambda x:sha256(f'{key}:{turn}:{method}:{i}:{x}'.encode()).digest()):
                                b=branch(method,variant,a,events=i==3)
                                b['equal']=all(a[f]==b[f] for f in ['k','n','output','ring','cand']+([] if variant=='plain' else ['bursts','actions']))
                                doc['rows'].append(dict(b,repeat=i,recorded_k=a['k'],recorded_moves=a['actions']))
                snap.restore();snap.check();seeds[rid]=anchor
                # Graph outputs may alias next step input buffers. Restore both copies.
                for dest,start in [(batch,frozen),(batch.spec_info,frozen.spec_info)]:
                    for name,t in vars(start).items():
                        if torch.is_tensor(t):getattr(dest,name).copy_(t)
                assert digest(seeds[rid])==doc['seed_hash'] and state_hash(worker,batch)==doc['state']
                doc['finished']=True
                write(fn,doc)
                print('BLOCK_DONE',phase,key,turn,len(doc['rows']),flush=True)
        result=forward(worker,batch,*args,**kw)
        n=int(result.accept_lens[0])
        history[rid]=update(history.get(rid,(.6,None)),n-1,result.early_record['k'],cfg['paper']['alpha'])
        tok.extend(result.next_token_ids.reshape(-1)[:n].tolist())
        return result
    eagle.EAGLEWorkerV2.forward_batch_generation=run
