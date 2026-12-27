"""Scheduler-side measurement of physical & logical concurrency. No synchronization for instrumentation in timed rounds."""
import os,json,collections,importlib
from pathlib import Path
from time import perf_counter_ns
from functools import wraps

def install():
    import runner,strict,torch
    from sglang.srt.managers.scheduler import Scheduler
    torch.set_float32_matmul_precision('highest')
    root=Path(os.environ['EARLY_ONLINE_OUT'])
    env=json.loads(os.environ['D_ARGS'])
    B=int(env['batch']);mode=env['backend'];ar=mode=='A';snap=mode=='S'
    tau=env['k']=='tau'; K=15 if tau else int(env['k'])
    diag=True
    records=[];info={};seeds={};current=None;pre=False;events={}
    active=None;mapping={}
    runner.install()
    strict.setup('aligned2',False,ar)
    native_process=Scheduler.process_batch_result
    native_run=Scheduler.run_batch
    def ids(batch):return [req.rid for req in batch.reqs]
    def marker(name,fn):
        if not diag or current is None:return fn()
        a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True)
        a.record();y=fn();b.record()
        current.setdefault('markers',[]).append((name,a,b))
        return y
    @wraps(native_run)
    def run(self,batch,*args,**kw):
        rec=None
        if batch.forward_mode.is_decode():
            for r in batch.reqs:
                if r.rid not in mapping:mapping[r.rid]=r.kv.mamba_pool_idx
        if ar and batch.forward_mode.is_decode() and batch.reqs:
            n=len(batch.reqs)
            rec=dict(rids=ids(batch),slots=[r.kv.req_pool_idx for r in batch.reqs],physical=0,
                k=[0]*n,graph_b=n,query_rows=n,proposal_width=0)
        y=native_run(self,batch,*args,**kw)
        if rec is not None:
            assert y.can_run_cuda_graph
            rec['graph_b']=int(self.tp_worker.model_runner.decode_cuda_graph_runner.bs)
            y.d_record=rec
        return y
    @wraps(native_process)
    def proc(self,batch,out,*a,**kw):
        rec=getattr(out,'d_record',None)
        if rec:
            before=[len(r.output_ids_through_stop) for r in batch.reqs]
            assert rec['rids']==ids(batch)
        res=native_process(self,batch,out,*a,**kw)
        if rec:
            after=[len(r.output_ids_through_stop) for r in batch.reqs]
            ns=[y-x for x,y in zip(before,after,strict=True)]
            rec.update(delivered=ns,before=before,accepted=list(out.num_correct_drafts_per_req_cpu) if not ar else [0]*len(ns))
            records.append(rec)
        return res
    Scheduler.run_batch=run;Scheduler.process_batch_result=proc
    if not ar:
        import attention,draft_grouped,coherent,snap_aligned
        from sglang.srt.layers.attention.linear.gdn_backend import GDNKernelDispatcher
        from sglang.srt.speculative import eagle_worker_v2 as eagle,eagle_utils,eagle_worker_common as common
        from sglang.srt.speculative.adaptive_runtime_state import SpecRuntimeState
        from sglang.srt.speculative.eagle_draft_cuda_graph_runner import EAGLEDraftCudaGraphRunner as DG
        from sglang.srt.speculative.eagle_draft_extend_cuda_graph_runner import EAGLEDraftExtendCudaGraphRunner as EG
        from sglang.srt.runtime_context import get_spec
        extend={};attention.WIDTH=K+1;attention.SPLITS=32
        attention.install('grouped',root,False)
        draft_grouped.install(extend)
        if tau:
            from sglang.srt.layers.attention.triton_backend import TritonAttnBackend as TB
            init_tb=TB.__init__
            @wraps(init_tb)
            def lazy_init(self,*a,**kw):
                init_tb(self,*a,**kw)
                if s.valid is None:
                    s.valid=torch.full((B,),16,device=self.device,dtype=torch.int32)
                    coherent.active_widths=snap_aligned.active_widths=s.valid
            TB.__init__=lazy_init
        module=importlib.import_module('sglang.kernels.ops.attention.fla.gdn_replayssm_spec_decode')
        assert module.gdn_replayssm_spec_decode is coherent.spec
        hit=collections.Counter()
        class State:
            valid=None
            seed_logits=None
            selected_logits=None
        s=State()
        def check(kw,key):
            if tau and s.valid is None:
                s.valid=torch.full((B,),16,device='cuda',dtype=torch.int32)
                coherent.active_widths=snap_aligned.active_widths=s.valid
            n=kw[key].numel()
            w,r=divmod(kw['v'].numel(),4096*n)
            assert not r and 1<=n<=B and w==attention.WIDTH and 2<=w<=16
            if torch.cuda.is_current_stream_capturing():hit[n,w]+=1
        def snapshot(self,**kw):
            assert snap
            check(kw,'cache_indices')
            if kw['intermediate_state_indices'] is not None:
                kw['intermediate_state_indices']=kw['intermediate_state_indices'][:kw['cache_indices'].numel()]
            return snap_aligned.snapshot(**kw)
        def replay(**kw):
            assert not snap
            check(kw,'ssm_state_indices')
            return coherent.spec(**kw)
        module.gdn_replayssm_spec_decode=replay
        GDNKernelDispatcher.target_verify=snapshot
        Worker=eagle.EAGLEWorkerV2
        Draft=eagle.EagleDraftWorker
        init0=Worker.init_cuda_graphs
        base_draft=Draft.draft;draft_fwd=Draft.draft_forward
        base_forward=Worker.forward_batch_generation
        base_verify=Worker.verify
        base_tail=Draft._draft_extend_for_decode
        base_greedy=eagle_utils.verify_tree_greedy_func
        base_commit=common.commit_mamba_states_after_verify
        base_build=Draft._rebuild_topk1_chain_buffers
        base_execute=DG.execute
        base_extend=EG.execute
        base_renorm=eagle.renorm_draft_probs
        base_reserve=eagle_utils.get_alloc_reserve_per_decode
        eagle_utils.get_alloc_reserve_per_decode=lambda:max(base_reserve(),2*(K+1))
        templates={};graphs={};segments={}
        def select(worker,k):
            t=perf_counter_ns()
            attention.WIDTH=k+1
            if tau:worker.apply_runtime_state(graphs[k])
            assert worker.speculative_num_steps==k and worker.adaptive_controller is None
            if current is not None and tau:current['switch_ns']=current.get('switch_ns',0)+perf_counter_ns()-t
        def chain(self):
            memo=self.__dict__.setdefault('_d_prealloc',{})
            if self.speculative_num_steps not in memo:
                base_build(self)
                memo[self.speculative_num_steps]=(self._topk1_parents_prealloc,self._topk1_score_indices_prealloc)
            else:self._topk1_parents_prealloc,self._topk1_score_indices_prealloc=memo[self.speculative_num_steps]
        @wraps(draft_fwd)
        def template(self,fb):
            if tau and self.speculative_num_steps==15 and torch.cuda.is_current_stream_capturing():
                templates[fb.batch_size]=fb
            return draft_fwd(self,fb)
        @wraps(init0)
        def init(self):
            # Bind persistent, independent, per-request bounds before the first bucket is captured.
            if tau and s.valid is None:
                s.valid=torch.full((B,),16,device='cuda',dtype=torch.int32)
                coherent.active_widths=snap_aligned.active_widths=s.valid
            free0=torch.cuda.mem_get_info()[0]
            init0(self)
            assert self.speculative_num_steps==K and self.adaptive_controller is None
            d=self.draft_worker;t=self.target_worker.model_runner
            buckets=[K]
            if tau:
                from decide_batch import Segments
                cfg=json.loads((Path(os.environ['W'])/'frozen.json').read_bytes())
                graphs[15]=SpecRuntimeState(15,16,d.draft_attn_backend,d.cuda_graph_runner,t.attn_backend,
                    t.decode_cuda_graph_runner,d.draft_extend_attn_backend,d.cuda_graph_runner_for_draft_extend)
                for h in [3,7,11]:
                    attention.WIDTH=h+1
                    graphs[h]=self.build_adaptive_runtime_state(h,h+1,cuda_graph_bs=list(range(1,B+1)))
                buckets=sorted(graphs);select(self,15)
                assert sorted(templates)==list(range(1,B+1)),list(templates)
                for n in templates:
                    segments[n]=Segments(d,templates[n],eagle,cfg).capture()
            for w in [h+1 for h in buckets]:
                for n in range(1,B+1):
                    assert hit[n,w]>=24 and hit[n,w]%24==0,(n,w,hit)
                    assert (w,n) in extend,(w,n,list(extend))
            dk=d.draft_runner.token_to_kv_pool.get_kv_buffer(next(iter(extend.values()))['layer'])
            assert len(dk)==2 and all(x.dtype==torch.bfloat16 for x in dk)
            info.update(captures=[(n,w,v) for (n,w),v in hit.items()],draft_ext=list(extend),
                target_splits=32,extend_splits=32,draft_dtype='BF16',buckets=buckets,
                graph_free_delta=free0-torch.cuda.mem_get_info()[0],tau_segments={i:q.graphs_created for i,q in segments.items()})
            runner.write(root/'dispatch.json',info)
        @wraps(base_renorm)
        def prefill_prob(logits,*a,**kw):
            if tau and pre:s.seed_logits=logits
            return base_renorm(logits,*a,**kw)
        @wraps(base_extend)
        def ext(self,fb,*a,**kw):
            y=base_extend(self,fb,*a,**kw)
            if current is not None:
                current['extend_graph']=True
                if tau:s.selected_logits=y.next_token_logits
            return y
        @wraps(base_execute)
        def execute(self,fb,*a,**kw):
            if current is None:return base_execute(self,fb,*a,**kw)
            n=len(current['rids']);current['draft_graph']=True
            if not tau:return base_execute(self,fb,*a,**kw)
            impl=self._replay_graph
            def chain_exec(key,frame):
                assert self.bs==self.raw_bs==n
                packed=segments[n].propose(torch.stack([seeds[r] for r in current['rids']]),current,diag)
                return None,None,packed,None
            self._replay_graph=chain_exec
            try:return base_execute(self,fb,*a,**kw)
            finally:self._replay_graph=impl
        def dynamic(self,batch):
            inp=batch.spec_info;n=len(batch.reqs);w=active
            fb,can=eagle.prepare_for_draft(inp,w.req_to_token_pool,batch,self.cuda_graph_runner,self.draft_runner,1,15)
            assert can and not get_spec().speculative_use_rejection_sampling
            _,_,chain,prob=self.cuda_graph_runner.execute(fb)
            k=current['physical']
            assert chain.shape==(n,k)
            select(w,k)
            s.valid[:n].copy_(torch.tensor([z+1 for z in current['k']],device='cuda',dtype=torch.int32))
            return eagle.build_eagle_verify_input(batch,inp,self._topk1_parents_prealloc[:n],self._topk1_score_indices_prealloc[:n],
                chain,prob,target_worker=w.target_worker,topk=1,num_steps=k,num_draft_tokens=k+1,
                tree_mask_mode=self.tree_mask_mode,device=self.device)
        def draft(self,batch):
            return marker('proposal',lambda:dynamic(self,batch) if current is not None and tau else base_draft(self,batch))
        def greedy(*a,**kw):
            if current is not None and tau:
                c=kw['candidates']
                assert c.shape==(len(current['k']),current['physical']+1)
                # Prune links beyond each row's effective depth only after target forward.
                cols=torch.arange(c.size(1),device=c.device)
                kw['candidates']=c.masked_fill(cols[None,:]>=s.valid[:c.size(0),None],-1)
                current['masked']=True
            return base_greedy(*a,**kw)
        @wraps(base_commit)
        def commit(*a,**kw):
            if current is not None:current['commit_calls']=current.get('commit_calls',0)+1
            return marker('commit',lambda:base_commit(*a,**kw))
        @wraps(base_verify)
        def verify(self,batch,*a,**kw):
            if current is None:return base_verify(self,batch,*a,**kw)
            n=len(current['rids']);width=current['physical']+1
            assert batch.spec_info.draft_token.numel()==n*width
            if diag:
                c=batch.spec_info.draft_token.reshape(n,width).clone()
                pos=batch.spec_info.positions.reshape(n,width)
                assert torch.equal(pos,batch.seq_lens[:,None]+torch.arange(width,device=pos.device))
            y=marker('verify_commit',lambda:base_verify(self,batch,*a,**kw))
            if diag:
                z=y.logits_output.next_token_logits.argmax(-1).view(n,width)
                logits=z.tolist()
                emits=y.next_token_ids.view(n,width).tolist()
                for proposed,picked,greedy_top,cap,got in zip(c.tolist(),emits,logits,current['k'],y.accept_lens.tolist(),strict=True):
                    assert 1<=got<=cap+1 and picked[:got]==greedy_top[:got]
                    assert proposed[1:got]==picked[:got-1] and (got==cap+1 or proposed[got]!=picked[got-1])
                loc=batch.out_cache_loc.view(n,width)
                assert loc.unique().numel()==n*width
                current['kv_slots']=loc.tolist()
            return y
        @wraps(base_tail)
        def tail(self,*a,**kw):
            return marker('extend',lambda:base_tail(self,*a,**kw))
        def ring(pool,slots):
            return torch.stack([getattr(pool,'replayssm_'+k)[slots].long() for k in ('write_pos','cache_base','is_flush')],1).tolist()
        @wraps(base_forward)
        def forward(worker,batch,*a,**kw):
            nonlocal current,active,pre
            if not batch.reqs:return base_forward(worker,batch,*a,**kw)
            rids=ids(batch);n=len(rids)
            if batch.forward_mode.is_extend() or batch.is_extend_in_batch:
                pre=True;s.seed_logits=None
                try:
                    y=base_forward(worker,batch,*a,**kw)
                    if tau:
                        assert s.seed_logits is not None and len(s.seed_logits)==n
                        for rid,values in zip(rids,s.seed_logits.clone().unbind(0),strict=True):seeds[rid]=values
                    return y
                finally:pre=False
            active=worker
            current=rec=dict(rids=rids,slots=[r.kv.req_pool_idx for r in batch.reqs],
              physical=K,k=[K]*n,proposal_width=K,sync_ns=0,switch_ns=0)
            try:
                if tau:select(worker,K)
                if diag or not snap:
                    rp=worker.req_to_token_pool
                    ix=rp.translate_mamba_indices(rp.get_mamba_indices(batch.req_pool_indices)).long()
                    cache=rp.mamba_pool
                    if not snap:
                        old=cache.replayssm_is_flush[ix]
                        need=cache.replayssm_write_pos[ix]+K+1>32
                        cache.replayssm_is_flush[ix]=torch.bitwise_or(old,need.to(old.dtype))
                    if diag:
                        rec['state_slots']=ix.tolist()
                        assert min(rec['state_slots'])>=0 and len(set(rec['state_slots']))==n
                        if not snap:rec['ring0']=ring(cache,ix)
                y=base_forward(worker,batch,*a,**kw)
                w=rec['physical']+1
                assert y.can_run_cuda_graph and y.speculative_num_draft_tokens==w
                graph=worker.target_worker.model_runner.decode_cuda_graph_runner
                rec.update(graph_b=int(graph.bs),query_rows=int(graph.raw_num_token))
                assert rec['graph_b']==n and rec['query_rows']==w*n
                assert rec.get('commit_calls')==1 and rec.get('extend_graph') and (K==1 or rec.get('draft_graph')),list(rec)
                if tau:
                    assert rec['masked']
                    rows=w*torch.arange(n,device=y.accept_lens.device)+y.accept_lens.long()-1
                    next_seeds=s.selected_logits.index_select(0,rows)
                    for rid,v in zip(rids,next_seeds.unbind(0),strict=True):seeds[rid]=v
                if diag:
                    accepted=rec['commits']=y.accept_lens.tolist()
                    if not snap:
                        rec['ring1']=ring(cache,ix)
                        for j,((p,base,f),nxt,num) in enumerate(zip(rec['ring0'],rec['ring1'],accepted,strict=True)):
                            advance=num if f else p+num
                            assert f or p+w<=32
                            assert nxt==[advance,(base+p)%32 if f else base,int(advance+2*w>32)],(nxt,p,base,f,num,w)
                y.d_record=rec
                return y
            finally:active=None;current=None
        Worker.init_cuda_graphs=init;Worker.verify=verify;Worker.forward_batch_generation=forward
        Draft.draft_forward=template;Draft.draft=draft;Draft._draft_extend_for_decode=tail
        if tau:Draft._rebuild_topk1_chain_buffers=chain
        eagle.renorm_draft_probs=prefill_prob
        eagle_utils.verify_tree_greedy_func=greedy;common.commit_mamba_states_after_verify=commit
        DG.execute=execute;EG.execute=ext
    status0=Scheduler.get_internal_state
    @wraps(status0)
    def status(self,*a,**kw):
        nonlocal diag
        y=status0(self,*a,**kw)
        later=(root/'instrument').exists()
        if records:
            if diag:torch.cuda.synchronize()
            captured={rid:int(slot) for rid,slot in mapping.items()}
            for rec in records:
                mapped=[captured[rid] for rid in rec['rids']]
                if 'state_slots' in rec:assert mapped==rec['state_slots']
                rec['independent_slots']=mapped
                rec['ms']={k:p.elapsed_time(q) for k,p,q in rec.pop('markers',[])}
            runner.write(root/'last.private.json',records)
            records.clear();seeds.clear();mapping.clear()
        diag=later
        y.internal_state['d_runtime']=dict(info,allocated=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved(),
           token_capacity=int(self.tp_worker.model_runner.token_to_kv_pool.size))
        torch.cuda.reset_peak_memory_stats()
        return y
    Scheduler.get_internal_state=status

