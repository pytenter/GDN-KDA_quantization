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
    old={};cost_only=phase=='q4cost';anchors=read(folder/'anchors.json')
    marked={};epoch=os.environ['TASK'];dev=int(os.environ['DEVICE'])
    methods=['linear11','linearM211'] if cost_only else ['fixed'+str(j) for j in range(1,16)]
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
        _,g,key,src,rep=rid.split(':');assert src=='linear11'
        refpath=folder/'out'/f'p1ar{dev}'/'requests'/f'early:{g}:{key}:ar:0.json'
        ref=read(refpath)['ids']
        turn=counts.get(rid,0);counts[rid]=turn+1
        prefix=int(batch.seq_lens[0]);tok=issued.setdefault(rid,[int(batch.spec_info.bonus_tokens[0])])
        assert len(tok)==prefix-len(req.origin_input_ids)+1 and tok[-1]==int(batch.spec_info.bonus_tokens[0])
        prior=old.get(key+':'+src,{})
        planned=[p for p in anchors[key] if p<=len(tok) and (rid,p) not in marked]
        for p in planned:marked[rid,p]=len(tok)
        at_div=phase=='div' and prior.get('before')==len(tok)
        check=phase=='smoke' or at_div
        fn=root/'cross'/f'{g}-{key}-{src}-{len(tok)}.json'
        if (planned or at_div) and not any(v in (248044,248046) for v in tok) and len(tok)+16<=len(ref):
            assert ref[:len(tok)]==tok
            tag=ids_hash(list(req.origin_input_ids)+tok)
            if fn.exists():
                saved=read(fn)
                assert saved['protocol']==protocol and saved['source']==src and saved['plan']==planned and saved['key']==key
                assert saved['prefix']==tag and saved['finished'] and saved['config']==methods
            else:
                guard(worker,batch)
                snap=Snapshot(torch,worker,batch,prefix,attention.LAYERS,control['extend'][4]['layer'],planned[0]==anchors[key][0],16,32)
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
                    extra=[];replace=[]
                    if events:
                        from sglang.srt.speculative import eagle_worker_common as common
                        from functools import wraps
                        def mark(owner,m,name):
                            fn=getattr(owner,m)
                            a1,b1=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                            @wraps(fn)
                            def timed_call(*a,**kw):
                                a1.record();res=fn(*a,**kw);b1.record();extra.append((name,a1,b1))
                                return res
                            setattr(owner,m,timed_call);replace.append((owner,m,fn))
                        mark(worker.target_worker,'forward_batch_generation','target_forward')
                        mark(common,'commit_mamba_states_after_verify','commit')
                        mark(common,'eagle_sample','sample')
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
                        for obj,m,fn in replace:setattr(obj,m,fn)
                        assert len(extra)==3
                        rec['stages']=[(tag,ev.elapsed_time(end))for tag,ev,end in log['events']+extra]
                        if method.startswith('linear'):
                            import inspect
                            from reference import decision
                            seg=control['p_values']
                            end=rec['decisions'][-1]
                            h=seg[0,:end].cpu().numpy()
                            rec['forecast']=[]
                            for m,a in zip(rec['decisions'],rec['actions']):
                                predicted,_,q,_=decision(cfg,g,method,m,h)
                                assert a==predicted,(a,predicted,key)
                                rec['forecast'].append([float(u) for u in q])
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

                def same(a,b):
                    for field in ['k','n','output','cand','ring']:
                        assert a[field]==b[field],(key,field,a['method'],b['method'])
                def timed(method,**kw):
                    row=branch(method,**kw)
                    assert row['output']==ref[len(tok):len(tok)+row['n']],(key,method,len(tok))
                    return row
                if not cost_only:
                    dry={m:timed(m) for m in methods}
                    for r in range(3):
                        for j,m in enumerate(sorted(methods,key=lambda m:order(f'{tag}|{m}|{r}'))):
                            v=timed(m);same(dry[m],v)
                            doc['rows'].append(dict(v,repeat=r,order=j))
                    doc['diag']=[]
                    for m in methods:
                        v=timed(m,events=True);same(dry[m],v)
                        doc['diag'].append(v)
                    doc['equal_chain']=all(dry['fixed15']['cand'][:len(v['cand'])]==v['cand'] for v in dry.values())
                    doc['L']=dry['fixed15']['n']-1
                    doc['equal_accept']=all(v['n']==1+min(v['k'],doc['L']) for v in dry.values())
                else:
                    for m in methods:
                        a=timed(m)
                        for kind in ('segment','device','plain','online'):same(a,timed(m,variant=kind,prior=a))
                        for r in range(3):
                            for j,kind in enumerate(sorted(('segment','device','plain','online'),key=lambda t:order(f'{tag}|{r}|{t}'))):
                                v=timed(m,variant=kind,prior=a)
                                same(a,v)
                                if kind!='plain':assert v['bursts']==a['bursts'] and v['actions']==a['actions']
                                doc['rows'].append(dict(v,repeat=r,order=j))
                    doc['diag']=[]
                    for m in methods:doc['diag'].append(timed(m,events=True))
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
        pass
        tok.extend(result.next_token_ids.reshape(-1)[:n].tolist())
        return result
    eagle.EAGLEWorkerV2.forward_batch_generation=run
