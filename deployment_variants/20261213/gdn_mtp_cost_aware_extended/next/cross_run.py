"""Continuous Qwen NEXTN with native fixed, eager, or segmented draft execution."""

from argparse import ArgumentParser
from collections import defaultdict
from contextlib import contextmanager
from functools import wraps
from hashlib import sha256
import os
from pathlib import Path
from time import perf_counter,perf_counter_ns
from types import SimpleNamespace
from statistics import median

from plan import write
from prepare import CAP,DATASETS,file_hash,ids_hash,read


FIXED=tuple(f"fixed{k}" for k in range(3,8))
FORMAL=(*FIXED,"hibana","svip","svip-opt","dloop","interval","single","uncertain","utility")
ABLATIONS=tuple(f"forced-{letter}" for letter in "ABCDEFGH")


def fallback_config():
    from signals import vector
    import numpy as np
    models={}
    groups={}
    identity=lambda n,j:dict(mean=[0.]*n,std=[1.]*n,w=[[0.]*j for _ in range(n)],b=[0.]*j)
    for m in range(1,7):
        d=vector(np.zeros((1,m,8),np.float32),"F").shape[1]
        models[str(m)]=dict(model=identity(d,7),m=m,family="F")
    for g in DATASETS:
        groups[g]=dict(family="F",m=3,interval=2,cost=[.029,.031,.033,.037,.041],
                  hibana_slope=.08,dloop=-.9,svip_h=.5,uncertain_thresholds=[.28,.75],rho=120.,
                  utility={str(m):{str(b):identity(len(models[str(m)]["model"]["mean"]),1)
                                  for b in range(1,min(4,6-m)+1)} for m in range(1,7)})
    return dict(groups=groups,models=models)


def install():
    import runner
    import torch
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.model_executor.forward_context import ForwardContext,forward_context
    from sglang.srt.models.qwen3_5_mtp import Qwen3_5ForCausalLMMTP
    from sglang.srt.speculative import eagle_worker_v2 as eagle
    from sglang.srt.speculative.eagle_draft_cuda_graph_runner import EAGLEDraftCudaGraphRunner
    from sglang.srt.runtime_context import get_spec

    from control_cuda import DeviceRules
    from draft_segments import Captures
    from features import logits_metrics,vocab_entropy
    from hibana_feedback import HibanaFeedback
    from policies import History,hibana
    import attention
    import paired

    root=Path(os.environ["EARLY_ONLINE_OUT"])
    config=read(root/"controller.json")
    mode=os.environ["EARLY_ONLINE_MODE"]
    wide=mode in ("wide-qualify","wide-dloop")
    maximum=12 if wide else 7
    ring_length=32 if wide else 16
    profiling=mode in ("qualify","timeline","wide-qualify")
    trace=mode=="timeline"
    debug_stages=os.environ.get("EARLY_SYNC_DIAGNOSTIC")=="1"
    torch.set_float32_matmul_precision("highest")
    runner.install()
    control={}
    if wide:
        import paired_deep
        paired_deep.install(root,False,depths=(3,6,9,12),ring_length=32,
                            runtime_factory=lambda apply,*_:control.update(apply=apply))
    else:
        paired.install({"prompts":[]},root,False,runtime_factory=lambda apply,branch,extend:control.update(apply=apply,extend=extend))
    native_init=eagle.EAGLEWorkerV2.init_cuda_graphs
    native_forward=eagle.EAGLEWorkerV2.forward_batch_generation
    native_verify=eagle.EAGLEWorkerV2.verify
    native_tail=eagle.EagleDraftWorker._draft_extend_for_decode
    native_draft=eagle.EagleDraftWorker.draft
    native_draft_fwd=eagle.EagleDraftWorker.draft_forward
    native_chain=eagle.EagleDraftWorker._rebuild_topk1_chain_buffers
    native_draft_capture=EAGLEDraftCudaGraphRunner.capture_one_shape
    native_draft_execute=EAGLEDraftCudaGraphRunner.execute
    native_mtp=Qwen3_5ForCausalLMMTP.forward
    native_status=Scheduler.get_internal_state
    native_process=Scheduler.process_batch_result

    prototypes={}
    ext={}
    capture_owner=None
    latest_prefill=None
    segments=None
    rules=None
    active=None
    checked_features=set()
    eager_hist=defaultdict(History)
    hibana_feedback=defaultdict(HibanaFeedback)
    previous={}
    seeds={}
    records=defaultdict(list)
    last_done={}
    last_depth={}
    traced_requests=set()

    @contextmanager
    def trace_range(label):
        if trace:
            torch.cuda.nvtx.range_push(label)
        try:
            yield
        finally:
            if trace:
                torch.cuda.nvtx.range_pop()

    @wraps(native_draft_capture)
    def draft_capture(self,*a,**kw):
        nonlocal capture_owner
        capture_owner=self
        try:
            return native_draft_capture(self,*a,**kw)
        finally:
            capture_owner=None

    @wraps(native_draft_fwd)
    def draft_fwd(self,fb):
        if capture_owner is not None and torch.cuda.is_current_stream_capturing():
            prototypes[id(capture_owner)]=fb
        return native_draft_fwd(self,fb)

    @wraps(native_chain)
    def native_chain_once(self):
        if self.topk!=1:
            return native_chain(self)
        if not hasattr(self,"_early_native_shapes"):
            self._early_native_shapes={}
        k=self.speculative_num_steps
        if k not in self._early_native_shapes:
            native_chain(self)
            self._early_native_shapes[k]=(self._topk1_parents_prealloc,self._topk1_score_indices_prealloc)
        else:
            self._topk1_parents_prealloc,self._topk1_score_indices_prealloc=self._early_native_shapes[k]

    @wraps(native_mtp)
    def mtp(self,ids,pos,fb,*a,**kw):
        nonlocal latest_prefill
        out=native_mtp(self,ids,pos,fb,*a,**kw)
        if torch.cuda.is_current_stream_capturing() and fb.forward_mode.is_draft_extend_v2():
            ext[attention.WIDTH]=out.next_token_logits
        elif active is not None and active["prefill"]:
            latest_prefill=out.next_token_logits
        return out

    @wraps(native_init)
    def init(self):
        nonlocal segments,rules
        native_init(self)
        if mode=="native-only":
            return
        control["apply"](self,maximum)
        d=self.draft_worker
        template=prototypes[id(d.cuda_graph_runner)]
        segments=Captures(d,d.cuda_graph_runner,template,eagle,lambda:None,keep_hidden=False,
                          depth=maximum,blockwise=wide).capture()
        if not wide:
            rules=DeviceRules(config,segments.values,{g:v["interval"] for g,v in config["groups"].items()},segments._graph)
            rules.warm()
        # Capture predictor shapes at startup. Full vocabulary statistics stay
        # in their own graphs so the controlled timing can isolate each cost.
        control["apply"](self,3)
        print("EARLY_SEGMENTS_READY",segments.graphs_created,len(segments.graphs),len(segments.parts_graphs),flush=True)

    def ev(label,fn):
        with trace_range("early/stage/"+label):
            if not profiling:
                return fn()
            a=torch.cuda.Event(enable_timing=True)
            b=torch.cuda.Event(enable_timing=True)
            a.record()
            check=debug_stages and active["key"].startswith("warm-")
            if check:
                print("EARLY_STAGE",active["method"],active["key"],label,"enter",flush=True)
                torch.cuda.synchronize()
            ret=fn()
            if check:
                torch.cuda.synchronize()
                print("EARLY_STAGE",active["method"],active["key"],label,"exit",flush=True)
            b.record()
            active["events"].append((label,a,b))
            return ret

    def select(worker,k):
        t=perf_counter_ns()
        control["apply"](worker,k)
        active["switch_ns"]+=perf_counter_ns()-t

    def scalar(tensor):
        t=perf_counter_ns()
        with trace_range("early/cpu-scalar"):
            value=int(tensor.item())
        active["sync_ns"]+=perf_counter_ns()-t
        return value

    def decision(group,kind,left,m,read_host=True):
        assert m>left and m<7
        ev("feature",lambda:segments.observe(left,m))
        if mode=="qualify" and (group,left,m) not in checked_features:
            native=logits_metrics(segments.logits[left:m])
            got=segments.values[0,left:m]
            truth=torch.stack((native[:,0],native[:,1],native[:,0]-native[:,1],
                native[:,2],native[:,3],native[:,0].clamp_min(1e-30).log()),dim=1)
            actual=got.index_select(1,got.new_tensor([0,1,2,3,4,6],dtype=torch.long))
            torch.testing.assert_close(actual,truth,atol=3e-5,rtol=4e-5)
            assert native[:,-1].long().tolist()==segments.tokens[0,left:m].tolist()
            active["feature_max_delta"]=float((actual-truth).abs().max())
            checked_features.add((group,left,m))
        value=ev("predict",lambda:rules.output(group,kind,m))
        active["decisions"].append(m)
        return scalar(value) if read_host else None

    def feature_only(left,m):
        ev("feature",lambda:segments.observe(left,m))

    def piece(a,b,keep):
        if b==a:
            return
        ev("draft_segment",lambda:segments.stage(a,b,keep))
        active["bursts"].append(b-a)
        active["draft_graph_steps"]+=b-a

    def measure_checks(group):
        folder=root/"read-cost"
        folder.mkdir(exist_ok=True)
        dest=folder/f"{group}.json"
        if dest.exists():
            return
        torch.cuda.synchronize()
        samples=defaultdict(list)
        for cycle in range(33):
            order=[(j+cycle)%6+1 for j in range(6)]
            for m in order:
                started=perf_counter_ns()
                segments.observe(0,m)
                value=rules.output(group,"profile",m)
                wait=perf_counter_ns()
                choice=int(value.item())
                stopped=perf_counter_ns()
                assert max(3,m)<=choice<=7
                if cycle:
                    a,b,c=(torch.cuda.Event(enable_timing=True) for _ in range(3))
                    a.record()
                    segments.observe(0,m)
                    b.record()
                    value=rules.output(group,"profile",m)
                    c.record()
                    assert int(value.item())==choice
                    samples[m].append(dict(host_seconds=(stopped-started)*1e-9,
                        scalar_seconds=(stopped-wait)*1e-9,feature_gpu_ms=a.elapsed_time(b),
                        predictor_gpu_ms=b.elapsed_time(c)))
        write(dest,dict(method="warmed CUDA Graph with eager scalar dispatch",by_observed={
            str(m):{key:median(r[key] for r in rows) for key in rows[0]} for m,rows in samples.items()},
            samples=samples))

    def segmented_chain(fb):
        group=active["group"]
        method=active["method"]
        previous_m=1
        used=0
        have_seed=active["seed"] is not None
        end_without_read=method=="forced-C" or method=="switch"
        assert have_seed or end_without_read
        ev("seed",lambda:segments.start(active["seed"] if not end_without_read else None))
        if method in ("dloop-wide","forced-wide"):
            left=1
            for k in (3,6,9,12):
                piece(left,k,True)
                if k==12:
                    break
                feature=ev("feature",lambda:segments.observe(k-3,k))
                gate=ev("predict",lambda:(feature[0,k-3:k,6].sum()<config["groups"][group]["dloop"]))
                active["decisions"].append(k)
                if method=="dloop-wide" and scalar(gate):
                    break
                left=k
        elif method=="profile-read":
            piece(1,7,True)
            measure_checks(group)
            k=7
        elif method in ("forced-C","forced-D","forced-E","forced-F"):
            piece(1,3,method!="forced-C")
            if method=="forced-D":
                feature_only(0,3)
            elif method in ("forced-E","forced-F"):
                decision(group,"profile",0,3,read_host=method=="forced-F")
            piece(3,7,method!="forced-C")
            k=7
        elif method=="switch":
            k=active["switch_depth"]
            middle=min(2,k)
            piece(1,middle,False)
            piece(middle,k,False) if k==7 else piece(middle,k,True)
        elif method=="forced-H":
            piece(1,3,True)
            for n in range(3,7):
                decision(group,"svip-opt",used,n,read_host=False)
                used=n
                piece(n,n+1,True)
            k=7
        else:
            g=config["groups"][group]
            m={"svip-opt":3,"dloop":3,"single":g["m"],
               "interval":g["interval"],"uncertain":1,"utility":1}[method]
            while True:
                piece(previous_m,m,True)
                if m==7:
                    k=7
                    break
                answer=decision(group,method,used,m)
                active["actions"].append(answer)
                if answer<=7:
                    assert max(3,m)<=answer<=7,(method,m,answer)
                    piece(m,answer,True)
                    k=answer
                    break
                following=answer-8
                assert m<following<=7,(method,m,answer)
                previous_m,used,m=m,m,following
        assert sum(active["bursts"])==k-1
        active["k"]=k
        d=segments.draft
        return (d._topk1_parents_prealloc[:1],d._topk1_score_indices_prealloc[:1],
                segments.tokens[:,:k].contiguous(),None)

    def eager_steps(worker,batch):
        d=worker.draft_worker
        inp=batch.spec_info
        fb,_=eagle.prepare_for_draft(inp,worker.req_to_token_pool,batch,d.cuda_graph_runner,d.draft_runner,1,7)
        d.draft_attn_backend.init_forward_metadata(fb)
        fb.mark_forward_metadata_ready()
        loc=eagle.per_step_draft_out_cache_loc(fb.out_cache_loc,1,1,7)
        token=inp.topk_index
        hidden=inp.hidden_states
        output=[token]
        threshold=config["groups"][active["group"]]["svip_h"]**2
        force=active["method"]=="forced-G"
        for i in range(6):
            fb.input_ids=token.flatten()
            fb.out_cache_loc=loc[i]
            fb.spec_info.hidden_states=hidden
            def call():
                with forward_context(ForwardContext(attn_backend=d.draft_attn_backend.attn_backends[i])):
                    return d.draft_runner.forward(fb).logits_output
            value=ev("draft_eager",call)
            token=torch.argmax(value.next_token_logits,dim=-1,keepdim=True)
            hidden=value.hidden_states
            output.append(token)
            fb.positions.add_(1)
            m=len(output)
            active["bursts"].append(1)
            if 3<=m<7:
                entropy=ev("feature",lambda:vocab_entropy(value.next_token_logits))
                started=perf_counter_ns()
                with trace_range("early/cpu-scalar"):
                    stop=float(entropy[0])>threshold
                active["sync_ns"]+=perf_counter_ns()-started
                active["decisions"].append(m)
                if stop and not force:
                    break
        k=len(output)
        active["k"]=k
        select(worker,k)
        return eagle.build_eagle_verify_input(batch,inp,d._topk1_parents_prealloc[:1],
            d._topk1_score_indices_prealloc[:1],torch.cat(output,dim=1),None,
            target_worker=worker.target_worker,topk=1,num_steps=k,num_draft_tokens=k+1,
            tree_mask_mode=d.tree_mask_mode,device=d.device)

    @wraps(native_draft_execute)
    def draft_execute(self,fb,*a,**kw):
        if active is None or active["prefill"]:
            return native_draft_execute(self,fb,*a,**kw)
        if not active["segments"]:
            active["draft_graph_steps"]+=self.speculative_num_steps-1
            return native_draft_execute(self,fb,*a,**kw)
        assert self is segments.runner
        implementation=self._replay_graph
        self._replay_graph=lambda _,frame:segmented_chain(frame)
        try:
            return native_draft_execute(self,fb,*a,**kw)
        finally:
            self._replay_graph=implementation

    @wraps(native_draft)
    def draft(self,batch):
        if active is None or active["prefill"]:
            return native_draft(self,batch)
        worker=active["worker"]
        method=active["method"]
        if method in ("svip","forced-G"):
            return eager_steps(worker,batch)
        if method=="forced-B":
            inp=batch.spec_info
            fb,_=eagle.prepare_for_draft(inp,worker.req_to_token_pool,batch,self.cuda_graph_runner,self.draft_runner,1,7)
            self.draft_attn_backend.init_forward_metadata(fb)
            fb.mark_forward_metadata_ready()
            parent,scores,chain,prob=ev("draft_eager",lambda:self.draft_forward(fb))
            active["bursts"]=[6]
            return eagle.build_eagle_verify_input(batch,inp,parent,scores,chain,prob,
                target_worker=worker.target_worker,topk=1,num_steps=7,num_draft_tokens=8,
                tree_mask_mode=self.tree_mask_mode,device=self.device)
        if not active["segments"]:
            active["bursts"]=[active["k"]-1]
            return ev("draft_graph",lambda:native_draft(self,batch))
        inp=batch.spec_info
        fb,can=eagle.prepare_for_draft(inp,worker.req_to_token_pool,batch,self.cuda_graph_runner,self.draft_runner,1,maximum)
        assert can and self.cuda_graph_runner is segments.runner and not get_spec().speculative_use_rejection_sampling
        _,_,chain,prob=ev("draft_total",lambda:self.cuda_graph_runner.execute(fb))
        k=active["k"]
        assert chain.shape==(1,k)
        select(worker,k)
        parent,scores=self._topk1_parents_prealloc[:1],self._topk1_score_indices_prealloc[:1]
        return eagle.build_eagle_verify_input(batch,inp,parent,scores,chain,prob,target_worker=worker.target_worker,
              topk=1,num_steps=k,num_draft_tokens=k+1,tree_mask_mode=self.tree_mask_mode,device=self.device)

    @wraps(native_verify)
    def verify(self,batch,*a,**kw):
        if active is None or active["prefill"]:
            return native_verify(self,batch,*a,**kw)
        info=batch.spec_info
        width=active["k"]+1
        assert info.draft_token.numel()==info.draft_token_num==width
        if profiling:
            active["candidates"]=info.draft_token.tolist()
            active["verify_positions"]=info.positions.tolist()
        result=ev("target_verify",lambda:native_verify(self,batch,*a,**kw))
        if active["key"].startswith("warm-") or not active["audit"]:
            return result
        logits=result.logits_output.next_token_logits
        assert logits.shape[0]==width
        top=logits.float().topk(2,dim=-1)
        active["logit_top2"]=[[(int(i),float(v)) for i,v in zip(ids,values,strict=True)]
                              for ids,values in zip(top.indices.tolist(),top.values.tolist(),strict=True)]
        active["logits_sha256"]=sha256(logits.contiguous().view(torch.uint8).cpu().numpy()).hexdigest()
        return result

    @wraps(native_tail)
    def tail(self,*a,**kw):
        if active is None or active["prefill"]:
            return native_tail(self,*a,**kw)
        return ev("draft_extend",lambda:native_tail(self,*a,**kw))

    def state_slot(worker,batch):
        rp=worker.req_to_token_pool
        slot=int(rp.translate_mamba_indices(rp.get_mamba_indices(batch.req_pool_indices))[0])
        return rp.mamba_pool,slot

    def read_ring(worker,batch):
        pool,slot=state_slot(worker,batch)
        return [int(getattr(pool,"replayssm_"+k)[slot]) for k in ("write_pos","cache_base","is_flush")]

    def state_hash(worker,batch):
        pool,slot=state_slot(worker,batch)
        cache=pool.mamba_cache
        count=int(pool.replayssm_write_pos[slot])
        base=int(pool.replayssm_cache_base[slot])
        logical=(torch.arange(count,device=cache.temporal.device)+base)%pool.linear_replayssm_cache_len
        tensors=[x[:,slot] for x in cache.conv]+[cache.temporal[:,slot]]
        tensors.extend(getattr(cache,"replayssm_"+k)[:,slot].index_select(2,logical)
                       for k in ("d","k","g","rawv","rawk","beta"))
        h=sha256()
        for t in tensors:
            h.update(t.contiguous().view(torch.uint8).cpu().numpy())
        return h.hexdigest()

    def guard_ring(worker,batch):
        # A preceding shorter width can leave too few slots for width 13.
        # Merge sooner under the same rule for every W32 timing arm.
        pool=worker.req_to_token_pool
        indices=pool.translate_mamba_indices(pool.get_mamba_indices(batch.req_pool_indices)).long()
        cache=pool.mamba_pool
        old=cache.replayssm_is_flush[indices]
        need=cache.replayssm_write_pos[indices]+maximum+1>ring_length
        cache.replayssm_is_flush[indices]=torch.bitwise_or(old,need.to(old.dtype))

    @wraps(native_forward)
    def forward(worker,batch,*a,**kw):
        nonlocal active,latest_prefill
        if len(batch.reqs)!=1:
            return native_forward(worker,batch,*a,**kw)
        req,=batch.reqs
        cells=req.rid.split(":")
        if cells[0]!="early" or len(cells)!=5:
            return native_forward(worker,batch,*a,**kw)
        _,group,key,method,_=cells
        split=method in ("svip-opt","dloop","single","interval","uncertain","utility","switch","profile-read",
                         "dloop-wide","forced-wide",
                         "forced-C","forced-D","forced-E","forced-F","forced-H")
        seed_required=True
        record=active=dict(rid=req.rid,group=group,key=key,method=method,worker=worker,events=[],
             decisions=[],actions=[],bursts=[],sync_ns=0,switch_ns=0,draft_graph_steps=0,segments=split,
             prefill=bool(batch.forward_mode.is_extend() or batch.is_extend_in_batch))
        if record["prefill"]:
            latest_prefill=None
            try:
                out=native_forward(worker,batch,*a,**kw)
                if seed_required and latest_prefill is not None:
                    seeds[req.rid]=latest_prefill[-1:]
                return out
            finally:
                active=None
        start=perf_counter_ns()
        audited=(mode=="qualify" and method.startswith("forced-")) or (
            mode=="wide-qualify" and method in ("fixed12","forced-wide"))
        record["audit"]=audited and len(records[req.rid])<2
        request_trace=trace and not key.startswith("warm-")
        if request_trace and req.rid not in traced_requests:
            torch.cuda.cudart().cudaProfilerStart()
            traced_requests.add(req.rid)
        if request_trace:
            torch.cuda.nvtx.range_push(f"early/round/{group}/{method}")
        record["seed"]=seeds.get(req.rid)
        if wide:
            guard_ring(worker,batch)
        ring0=read_ring(worker,batch) if profiling else None
        edge_begin=torch.cuda.Event(enable_timing=True) if profiling else None
        edge_end=torch.cuda.Event(enable_timing=True) if profiling else None
        if edge_begin is not None:
            edge_begin.record()
        dep=maximum
        if method.startswith("fixed"):
            dep=int(method.removeprefix("fixed"))
        elif method=="hibana":
            h=hibana_feedback[req.rid]
            if req.rid in previous:
                k,accepted=previous.pop(req.rid)
                n=scalar(accepted[0])
                h.observe(k,n-1)
            dep=hibana(h.q,config["groups"][group]["hibana_slope"])
            record["decisions"].append(0)
        elif method=="switch":
            h=eager_hist[req.rid]
            record["switch_depth"]=(3,7,4,6,5)[h.total%5]
        record["k"]=dep
        select(worker,dep)
        try:
            out=native_forward(worker,batch,*a,**kw)
            used=record["k"]
            assert out.can_run_cuda_graph and out.speculative_num_draft_tokens==used+1
            graph=worker.target_worker.model_runner.decode_cuda_graph_runner
            assert graph.raw_num_token==used+1
            assert sum(record["bursts"])==used-1
            if method=="hibana":
                previous[req.rid]=(used,out.accept_lens)
            if seed_required:
                i=(out.accept_lens.to(torch.int64)-1).reshape(-1)
                seeds[req.rid]=ext[used+1].index_select(0,i)
            if edge_end is not None:
                edge_end.record()
                record["edge"]=(edge_begin,edge_end)
                n=int(out.accept_lens[0])
                if method=="switch":
                    eager_hist[req.rid].observe(used,n-1,n)
                after=read_ring(worker,batch)
                pos=record["verify_positions"][0]
                assert record["verify_positions"]==list(range(pos,pos+used+1))
                emitted=out.next_token_ids.reshape(-1)[:n].tolist()
                assert emitted[:-1]==record["candidates"][1:n]
                assert out.new_seq_lens.tolist()==[pos+n]
                w,base,fold=ring0
                advance=n if fold else w+n
                assert fold or w+used+1<=ring_length
                expect=[advance,(base+w)%ring_length if fold else base,int(advance+2*(used+1)>ring_length)]
                assert after==expect
                record.update(ring_before=ring0,ring_after=after,raw_emitted=emitted)
                if record["audit"]:
                    record["committed_state_sha256"]=state_hash(worker,batch)
            record["forward_wall_ns"]=perf_counter_ns()-start
            record["verify_width"]=used+1
            record["changed_width"]=last_depth.get(req.rid,used)!=used
            last_depth[req.rid]=used
            for k in ("worker","seed","segments","prefill"):
                del record[k]
            out.early_record=record
            return out
        finally:
            if request_trace:
                torch.cuda.nvtx.range_pop()
            active=None

    @wraps(native_process)
    def process(self,batch,out):
        if len(batch.reqs)!=1:
            return native_process(self,batch,out)
        req,=batch.reqs
        rid=req.rid
        if not rid.startswith("early:"):
            return native_process(self,batch,out)
        before=len(req.output_ids_through_stop)
        result=native_process(self,batch,out)
        after=len(req.output_ids_through_stop)
        now=perf_counter_ns()
        log=getattr(out,"early_record",None)
        if log is not None and after>before:
            accepted,=out.num_correct_drafts_per_req_cpu
            log.update(before=before,after=after,accepted=accepted,wall_ns=now-last_done[rid])
            records[rid].append(log)
            # The scheduler has already copied this statistic. Reuse it when
            # the current output has reached the CPU before the next draft.
            last=previous.get(rid)
            if log["method"]=="hibana" and last is not None and last[1] is out.accept_lens:
                previous.pop(rid)
                hibana_feedback[rid].observe(last[0],accepted)
        last_done[rid]=now
        return result

    @wraps(native_status)
    def status(self,*a,**kw):
        result=native_status(self,*a,**kw)
        if profiling and records:
            torch.cuda.synchronize()
        for rid,batches in records.items():
            for log in batches:
                markers=log.pop("events")
                if markers:
                    t0,t1=log.pop("edge")
                    log["gpu_interval_ms"]=t0.elapsed_time(t1)
                    log["timeline"]=[dict(stage=k,start_ms=t0.elapsed_time(a),end_ms=t0.elapsed_time(b))
                                      for k,a,b in markers]
            write(root/"rounds"/f"{rid}.json",batches)
            last_done.pop(rid,None)
            seeds.pop(rid,None)
            last_depth.pop(rid,None)
            eager_hist.pop(rid,None)
            hibana_feedback.pop(rid,None)
            previous.pop(rid,None)
            if rid in traced_requests:
                torch.cuda.cudart().cudaProfilerStop()
                traced_requests.remove(rid)
        records.clear()
        torch.cuda.reset_peak_memory_stats()
        return result

    EAGLEWorkerV2=eagle.EAGLEWorkerV2
    EAGLEWorkerV2.init_cuda_graphs=init
    EAGLEWorkerV2.forward_batch_generation=forward
    EAGLEWorkerV2.verify=verify
    eagle.EagleDraftWorker.draft_forward=draft_fwd
    eagle.EagleDraftWorker.draft=draft
    eagle.EagleDraftWorker._draft_extend_for_decode=tail
    eagle.EagleDraftWorker._rebuild_topk1_chain_buffers=native_chain_once
    EAGLEDraftCudaGraphRunner.capture_one_shape=draft_capture
    EAGLEDraftCudaGraphRunner.execute=draft_execute
    Qwen3_5ForCausalLMMTP.forward=mtp
    Scheduler.process_batch_result=process
    Scheduler.get_internal_state=status
    from cross_prefix import attach
    attach(torch,eagle,root,control,FORMAL,forward,seeds,previous,hibana_feedback,last_depth)


def request(engine,rid,ids,cap):
    opt=dict(temperature=0,top_k=1,top_p=1.,sampling_seed=1,max_new_tokens=cap,ignore_eos=False,no_stop_trim=True)
    start=perf_counter()
    first=None
    n0=0
    for packet in engine.generate(input_ids=ids,rid=rid,sampling_params=opt,stream=True):
        meta=packet["meta_info"]
        if first is None and meta["completion_tokens"]:
            first=perf_counter()
            n0=meta["completion_tokens"]
    end=perf_counter()
    out=packet["output_ids"]
    assert meta["id"]==rid and meta["prompt_tokens"]==len(ids) and meta["completion_tokens"]==len(out)
    assert first is not None and not meta.get("cached_tokens",0) and not meta.get("num_retractions",0)
    return dict(ids=out,output_sha256=ids_hash(out),output_tokens=len(out),first_tokens=n0,
        ttft=first-start,seconds=end-start,decode_seconds=end-first,decode_tokens=len(out)-n0,
        finish=meta["finish_reason"],verify_count=meta.get("spec_verify_ct"))


def case_list(root,suite,panel):
    if suite in ("qualify","overhead","timeline","wide-qualify"):
        plan=read(root/"revisit.json")
        eligible=[p for p in plan["prompts"] if p["role"]=="development"]
        spec=[]
        for g in DATASETS:
            chosen=min((p for p in eligible if p["group"]==g and 384<=p["archived_output_tokens"]<=900),
                key=lambda p:(abs(620-p["archived_output_tokens"]),p["key"]))
            spec.append(chosen)
        return plan,spec
    plan=read(root/"base/new-test.json")
    rows=plan["prompts"]
    if suite=="wide-dloop":
        rows=[r for r in rows if r["index"]<8]
    elif panel=="primary":
        rows=[r for r in rows if r["online_priority"]]
    if panel=="confirmation":
        rows=[r for r in rows if not r["online_priority"]]
    return plan,rows


def order_of(cases,methods,repeat):
    sort=lambda label:sha256(f"early-mtp-online-v1:{repeat}:{label}".encode()).digest()
    for case in sorted(cases,key=lambda v:sort(v["key"])):
        for method in sorted(methods,key=lambda m:sort(case["key"]+":"+m)):
            yield case,method


def receipt(engine,case,method,rep,tokens,out,cap):
    key,g=case["key"],case["group"]
    rid=f"early:{g}:{key}:{method}:{rep}"
    fn=out/"requests"/f"{rid}.json"
    raw=out/"rounds"/f"{rid}.json"
    if fn.exists():
        old=read(fn)
        assert old["input_sha256"]==case["input_sha256"] and old["method"]==method
        if method!="ar":
            assert old["rounds_sha256"]==file_hash(raw)
        return old
    ids=tokens[key]["input_ids"]
    assert ids_hash(ids)==case["input_sha256"]
    result=request(engine,rid,ids,cap)
    info=engine.get_server_info()["internal_states"][0]["motivation"]
    result.update(cross_sha256=file_hash(out/"cross"/(rid+".json")),key=key,group=g,method=method,repeat=rep,input_sha256=case["input_sha256"],rid=rid,
                  input_tokens=len(ids),torch_allocator=info.get("allocator"))
    if method!="ar":
        if not raw.exists():
            assert result["output_tokens"]==1
            write(raw,[])
        rows=read(raw)
        assert not rows or rows[0]["before"]==1 and rows[-1]["after"]==result["output_tokens"]
        assert sum(r["after"]-r["before"] for r in rows)==result["output_tokens"]-1
        assert len(rows)<=result["verify_count"]
        result["non_emitting_rounds"]=result["verify_count"]-len(rows)
        assert all(r["verify_width"]==r["k"]+1 for r in rows)
        result.update(rounds=len(rows),rounds_sha256=file_hash(raw),
                      proposed=sum(r["k"] for r in rows),accepted=sum(r["accepted"] for r in rows),
                      draft_steps=sum(r["k"]-1 for r in rows),graph_steps=sum(r["draft_graph_steps"] for r in rows),
                      decisions=sum(len(r["decisions"]) for r in rows))
    write(fn,result)
    print("EARLY_ONLINE",method,rep,key,result["output_tokens"],round(result["seconds"],3),
          result.get("graph_steps"),result.get("draft_steps"),flush=True)
    return result


def condition_check(out,cases,reps,strict):
    rows=[]
    for rep in reps:
        for p in cases:
            records={}
            for method in ABLATIONS:
                rid=f'early:{p["group"]}:{p["key"]}:{method}:{rep}'
                info=read(out/"requests"/f"{rid}.json")
                rounds=read(out/"rounds"/f"{rid}.json")
                records[method]=(info,rounds)
            base,canonical=records["forced-A"]
            for method,(info,rest) in records.items():
                shares=[(a,b) for a,b in zip(canonical,rest) if a["before"]==b["before"]]
                fields=("candidates","verify_positions","raw_emitted","ring_after") if strict else ("after","accepted","verify_width")
                mismatch=next((a["before"] for a,b in shares if
                    tuple(a[key] for key in fields)!=tuple(b[key] for key in fields)),None)
                audited=[(a,b) for a,b in shares if a.get("audit") and b.get("audit")]
                state_checks=sum(a["committed_state_sha256"]==b["committed_state_sha256"] for a,b in audited)
                logit_checks=sum(a["logits_sha256"]==b["logits_sha256"] for a,b in audited)
                same_trace=base["output_sha256"]==info["output_sha256"] and len(shares)==len(rest)==len(canonical)
                rows.append(dict(key=p["key"],group=p["group"],repeat=rep,method=method,
                     compared_rounds=len(shares),first_round_mismatch=mismatch,same_output=same_trace,
                     exact_logit_hash_matches=logit_checks,exact_state_hash_matches=state_checks,audited_rounds=len(audited),
                     final_widths=sorted({r["verify_width"] for r in rest})))
    passed=all(r["same_output"] and r["first_round_mismatch"] is None and r["final_widths"]==[8] for r in rows)
    write(out/"forced-equivalence.json",dict(rows=rows,passed=passed,physical_trace=strict))
    assert passed,("controlled schedule altered candidate or target behavior",rows)


def cli():
    import runner
    import sglang
    import torch
    import triton
    from sglang.srt.server_args import ServerArgs

    p=ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("--suite",choices=("qualify","overhead","timeline","online","ar","wide-qualify","wide-dloop"),required=True)
    p.add_argument("--tuning",type=Path)
    p.add_argument("--panel",choices=("primary","confirmation","all"),default="all")
    p.add_argument("--repeat",type=int)
    args=p.parse_args()
    root=Path(os.environ["MOTIVATION_ROOT"])
    out=args.out.resolve()
    for name in ("requests","rounds"):
        (out/name).mkdir(parents=True,exist_ok=True)
    plan,cases=case_list(root,args.suite,"primary")
    assert args.suite=="online" and args.repeat==0
    cases=[p for p in cases if p['index']<8]
    tokens=read(root/"input-tokens.json")
    cfg=read(args.tuning) if args.tuning else fallback_config()
    wide=args.suite in ("wide-qualify","wide-dloop")
    assert args.suite in ("qualify","overhead") or args.tuning is not None
    write(out/"controller.json",cfg)
    archive=plan["archived_manifest"]
    options=SimpleNamespace(config="A" if args.suite=="ar" else "B-Replay",eager=False,batch=1,
                            port=34795,mem_fraction=.94,phase="speed")
    ref=archive["argv"]
    capacity=int(ref[ref.index("--context-length")+1])
    argv=runner.flags(options,root/"models/Qwen3.5-9B",capacity,capacity+32,4096)
    if args.suite=="ar":
        argv+=["--enable-linear-replayssm","--linear-replayssm-cache-len","16"]
    else:
        argv[argv.index("--speculative-num-steps")+1]="12" if wide else "7"
        argv[argv.index("--speculative-num-draft-tokens")+1]="13" if wide else "8"
        if wide:
            argv[argv.index("--linear-replayssm-cache-len")+1]="32"
    parser=ArgumentParser()
    ServerArgs.add_cli_args(parser)
    parsed=ServerArgs.from_cli_args(parser.parse_args(argv))
    gpu=torch.cuda.get_device_properties(0)
    assert torch.cuda.device_count()==1 and gpu.name==archive["gpu"]
    assert "GPU-"+str(gpu.uuid).removeprefix("GPU-")==os.environ["MOTIVATION_GPU"]
    cap={"qualify":48,"overhead":384,"timeline":96,"wide-qualify":96}.get(args.suite,CAP)
    reps=[args.repeat] if args.repeat is not None else ([0] if args.suite in ("qualify","timeline","wide-qualify") else [0,1,2])
    if args.suite=="ar":
        methods=("ar",)
    elif args.suite in ("qualify","overhead"):
        methods=ABLATIONS
    elif args.suite=="timeline":
        methods=("fixed7","svip","svip-opt","dloop","single")
    elif args.suite=="wide-qualify":
        methods=("fixed12","forced-wide","dloop-wide")
    elif args.suite=="wide-dloop":
        methods=("fixed3","fixed6","fixed9","fixed12","dloop-wide")
    else:
        methods=("fixed5","svip-opt","dloop","utility")
    jobs=[(case,method,rep) for rep in reps for case,method in order_of(cases,methods,rep)]
    manifest=dict(argv=argv,suite=args.suite,methods=list(methods),repeats=reps,cap=cap,panel=args.panel,
        cases=[dict(key=c["key"],input_sha256=c["input_sha256"],group=c["group"]) for c in cases],
        gpu=gpu.name,gpu_uuid=os.environ["MOTIVATION_GPU"],model=archive["model"],controller=file_hash(out/"controller.json"),
        sglang=sglang.__version__,torch=torch.__version__,cuda=torch.version.cuda,triton=triton.__version__,
        code_sha256=file_hash(Path(__file__)),natural_stop=True,seed=1,ring=32 if wide else 16,
        hibana_feedback_sha256=file_hash(Path(__file__).with_name("hibana_feedback.py")))
    if (out/"manifest.json").exists():
        assert read(out/"manifest.json")==manifest
    else:
        write(out/"manifest.json",manifest)
    os.environ.update(EARLY_ONLINE_OUT=str(out),EARLY_ONLINE_MODE=args.suite,
                      MOTIVATION_CONFIG="A" if args.suite=="ar" else "B-Replay")
    if args.suite=="ar":
        runner.install()
    else:
        install()
    done,thread,device_memory=runner.peak_monitor()
    e=None
    try:
        e=sglang.Engine(server_args=parsed)
        physical=e.get_server_info()["internal_states"][0]["motivation"]
        write(out/"physical.json",physical)
        assert physical["buffers"]["temporal"]["dtype"]=="torch.float32"
        assert physical["ring_length"]==(32 if wide else 16)
        for g in DATASETS:
            warm=read(root/"inputs"/f"{g}.json")["warm"][0]
            for method in FORMAL:
                if args.suite in ("qualify","wide-qualify"):
                    print("EARLY_WARM",g,method,flush=True)
                request(e,f"early:{g}:warm-{g}:{method}:0",warm["input_ids"],16)
                e.get_server_info()
        for c,m,rep in jobs:
            receipt(e,c,m,rep,tokens,out,cap)
        if args.suite in ("qualify","overhead"):
            condition_check(out,cases,reps,args.suite=="qualify")
        if args.suite=="overhead":
            for c in cases:
                receipt(e,c,"profile-read",0,tokens,out,32)
                assert (out/"read-cost"/f'{c["group"]}.json').exists()
        if args.suite=="wide-qualify":
            comparisons=[]
            for c in cases:
                key,g=c["key"],c["group"]
                a,b=(read(out/"rounds"/f"early:{g}:{key}:{n}:0.json") for n in ("fixed12","forced-wide"))
                matches=[all(x[f]==y[f] for f in ("candidates","raw_emitted","ring_after","verify_positions"))
                         for x,y in zip(a,b,strict=True)]
                assert len(matches)>2 and all(matches)
                dyn=read(out/"rounds"/f"early:{g}:{key}:dloop-wide:0.json")
                assert all(r["k"] in (3,6,9,12) for r in dyn)
                comparisons.append(dict(key=key,exact_rounds=sum(matches),widths=sorted({r["verify_width"] for r in dyn})))
            write(out/"wide-equivalence.json",dict(passed=True,comparisons=comparisons))
        if args.suite=="qualify":
            for c in cases:
                r=receipt(e,c,"switch",0,tokens,out,64)
                rows=read(out/"rounds"/f'{r["rid"]}.json')
                assert set(range(4,9)).issubset({s["verify_width"] for s in rows})
                receipt(e,c,"single",0,tokens,out,48)
                receipt(e,c,"svip-opt",0,tokens,out,48)
                receipt(e,c,"dloop",0,tokens,out,48)
                receipt(e,c,"interval",0,tokens,out,48)
                receipt(e,c,"uncertain",0,tokens,out,48)
                receipt(e,c,"utility",0,tokens,out,48)
    finally:
        if e is not None:
            e.shutdown()
        done.set()
        thread.join(timeout=4)
        if device_memory:
            write(out/"memory.json",dict(peak_mib=max(p[1] for p in device_memory),samples=device_memory))
    write(out/"complete.json",dict(suite=args.suite,requests=len(jobs),passed=True))


if __name__=="__mp_main__":
    if os.environ["EARLY_ONLINE_MODE"]=="ar":
        import runner
        runner.install()
    else:
        install()
elif __name__=="__main__":
    cli()
