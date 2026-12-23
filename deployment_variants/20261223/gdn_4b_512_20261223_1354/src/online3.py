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


def hibana(q,c,maximum):
    return max(range(3,maximum+1),key=lambda k:sum(q**j for j in range(k+1))/(1+c*(k-1)))

def methods_for(info,M):
    methods=list(dict.fromkeys(('fixed3','fixed5','fixed7','fixed'+str(info['best_k']))))
    methods+=['hibana','svip-opt','dloop']
    if M>=9:methods+=['dloop-full']
    return methods+['single','interval','uncertain','utility','v2']

def setup_p0(ar):
    import strict
    strict.setup('aligned2',False,ar)
def install():
    import runner
    import torch
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.model_executor.forward_context import ForwardContext,forward_context
    from sglang.srt.models.qwen3_5_mtp import Qwen3_5ForCausalLMMTP
    from sglang.srt.speculative import eagle_worker_v2 as eagle
    from sglang.srt.speculative.eagle_draft_cuda_graph_runner import EAGLEDraftCudaGraphRunner
    from sglang.srt.runtime_context import get_spec

    from dispatch3 import Rules,first_visit
    from v3_segments import Captures
    from features import logits_metrics,vocab_entropy
    from hibana_feedback import HibanaFeedback

    import attention
    import paired

    root=Path(os.environ["EARLY_ONLINE_OUT"])
    config=read(root/"controller.json")
    mode=os.environ["EARLY_ONLINE_MODE"]
    maximum=config['cap']
    assert maximum in (7,15)
    ring_length=2*(maximum+1)
    checking=mode in ('qualify','diagnose') or os.getenv('ABL_MODE')=='p1check'
    profiling=checking or os.getenv('ABL_MODE')=='p1profile'
    trace=mode=="timeline"
    debug_stages=os.environ.get("EARLY_SYNC_DIAGNOSTIC")=="1"
    torch.set_float32_matmul_precision("highest")
    runner.install()
    setup_p0(False)
    control={}
    import paired_deep
    paired_deep.install(root,False,depths=tuple(range(1,maximum+1)),ring_length=ring_length,
                        runtime_factory=lambda apply,run,ext,tgt:control.update(apply=apply,extend=ext,targets=tgt))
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

    hibana_feedback=defaultdict(HibanaFeedback)
    previous={}
    from paper import Predictor,update,dv_step
    dv_history={}
    spec=None
    alpha=config['paper']['alpha']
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
        nonlocal segments,rules,spec
        native_init(self)
        if mode=="native-only":
            return
        control["apply"](self,maximum)
        d=self.draft_worker
        template=prototypes[id(d.cuda_graph_runner)]
        segments=Captures(d,d.cuda_graph_runner,template,eagle,lambda:None,keep_hidden=False,
                          depth=maximum).capture()
        dk=d.draft_runner.token_to_kv_pool.get_kv_buffer(control['extend'][4]['layer'])
        assert len(dk)==2 and all(x.dtype==torch.bfloat16 for x in dk)
        write(root/'draft_kv.json',dict(shapes=[list(t.shape)for t in dk],dtype=str(dk[0].dtype)))
        control['p_values']=segments.values
        rules=Rules(config,segments.values,segments._graph)
        rules.warm()
        assert segments.carry.shape==(1,2560) and segments.carry.dtype==torch.bfloat16
        spec=Predictor.load(config['paper'],segments,Path(os.environ['ABL_PANEL']))
        write(root/'predictor512.json',dict(**config['paper'],carry_dim=segments.carry.shape[-1],start=2,graph=True))
        if mode=="qualify" or checking:
            from parity import parity
            audit=parity(config,segments.values,rules.ready,segments.values.device)
            write(root/"eager-graph.json",audit)
            assert audit['pass_all'],str(audit['errors'])[:280]
            from actions import verify as verify_switches
            write(root/"switches.json",verify_switches(segments._graph))
            from checkgpu import test_scores
            test_scores(torch,segments,config,rules,root)
        write(root/"captures.json",dict(count=segments.graphs_created,decisions=len(rules.ready),target=attention.SPLITS,extend=sorted(control['extend']),widths=list(range(2,17))))
        if mode in ('qualify','diagnose','online'):
            checks=rules.check(config['cpu_checks'])
            assert checks>0
            write(root/'action-parity.json',dict(checks=checks,passed=True))
        # Capture predictor shapes at startup. Full vocabulary statistics stay
        # in their own graphs so the controlled timing can isolate each cost.
        control["apply"](self,3)
        print("EARLY_SEGMENTS_READY",segments.graphs_created,len(segments.graphs),len(segments.parts_graphs),flush=True)

    def ev(label,fn):
        with trace_range("early/stage/"+label):
            if not profiling and not control.get('events'):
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
        assert m>left and m<maximum
        replay=control.get('probe',{})
        if kind=='specpp':
            # d1 is already available. Its classifier is evaluated only after d2 is proposed.
            if m==1:
                if replay.get('type') not in ('segment','empty'):spec.acc.fill_(1.)
                return -1
            active["decisions"].append(m)
            if replay.get('type')=='empty':scalar(segments.tokens[0,0])
            if replay.get('type') not in ('segment','empty'):
                ev('predict',spec.graph.replay)
            if replay.get('type') in ('device','empty','segment'):return replay['moves'][m]
            stop=scalar(spec.stop)
            if checking:
                assert torch.isfinite(segments.carry).all()
                if not active['key'].startswith('warm-'):
                    with open(root/'carry-check.bf16','ab') as file:
                        file.write(segments.carry.contiguous().view(torch.uint8).cpu().numpy().tobytes())
                p=spec.model(segments.carry).softmax(-1)[0,1]
                assert torch.allclose(p,spec.prob,atol=1e-6)
                active.setdefault('spec_audit',[]).append([m,int(segments.tokens[0,m-2]),int(segments.tokens[0,m-1]),float(p),float(spec.acc),stop])
            return m if stop else (15 if m==14 else -1)
        if kind=='dv':
            active["decisions"].append(m)
            if replay.get('type')=='empty':scalar(segments.tokens[0,0])
            if replay.get('type') not in ('segment','empty'):
                ev('feature',segments.p_only[m-1].replay)
            if replay.get('type') in ('device','empty','segment'):return replay['moves'][m]
            t=perf_counter_ns()
            p=segments.values[0,m-1,0].item()
            active["sync_ns"]+=perf_counter_ns()-t
            if checking:
                torch.testing.assert_close(segments.logits[m-1].softmax(-1).max(),segments.values[0,m-1,0],rtol=4e-5,atol=3e-5)
                active.setdefault('dv_audit',[]).append(p)
            return dv_step(p,active["gamma"],m)
        small=(kind.startswith(("lean","linear")) or kind in ('topgate','lean','late','stride','last','linear','noadd','linno','c4','c4no','risk')) and replay.get('type')!='generic'
        svip=kind.startswith('svip-')
        if replay.get('type')=='segment':
            value=None
        elif replay.get('type')=='empty':
            scalar(segments.tokens[0,0])
        else:
            if small:
                for i in range(left,m):
                    ev('feature',segments.p_only[i].replay)
            elif svip:
                assert m-left==1
                ev('feature',segments.entropy[left].replay)
            else:ev("feature",lambda:segments.observe(left,m))
        if checking and not active["key"].startswith("warm-") and (group,left,m,kind) not in checked_features:
            native=logits_metrics(segments.logits[left:m])
            assert segments.logits.shape[-1]==248320
            if svip:
                ent=vocab_entropy(segments.logits[left:m])
                torch.testing.assert_close(ent,segments.values[0,left:m,4],atol=3e-5,rtol=4e-5)
                active['svip_checked']=True
            got=segments.values[0,left:m]
            truth=torch.stack((native[:,0],native[:,1],native[:,0]-native[:,1],
                native[:,2],native[:,3],native[:,0].clamp_min(1e-30).log()),dim=1)
            actual=got.index_select(1,got.new_tensor([0,1,2,3,4,6],dtype=torch.long))
            if small:actual,truth=actual[:,:1],truth[:,:1]
            if svip:actual,truth=actual[:,4:5],truth[:,4:5]
            torch.testing.assert_close(actual,truth,atol=3e-5,rtol=4e-5)
            assert native[:,-1].long().tolist()==segments.tokens[0,left:m].tolist()
            active["feature_max_delta"]=float((actual-truth).abs().max())
            checked_features.add((group,left,m,kind))
        if replay.get('type') not in ('segment','empty'):value=ev("predict",lambda:rules.output(group,kind,m))
        active["decisions"].append(m)
        if replay.get('type') in ('segment','empty','device'):
            return replay['moves'][m]
        a=scalar(value)
        if checking and not active['key'].startswith('warm-'):
            from reference import decision as ref
            h=segments.values[0,:m].cpu().numpy()
            exp,gap,_,_=ref(config,group,kind,m,h)
            if svip:
                exp0=m if h[m-1,4]>config['bounds'][group][kind] else (-1 if m<14 else 15)
                assert exp0==exp
            assert a==exp,(kind,m,a,exp,gap)
            active.setdefault('checked_actions',[]).append([int(m),int(a),float(gap)])
        return a

    def piece(a,b,keep):
        if b==a:
            return
        ev("draft_segment",lambda:segments.stage(a,b,keep))
        active["bursts"].append(b-a)
        active["draft_graph_steps"]+=b-a

    def segmented_chain(fb):
        group=active["group"]
        method=active["method"]
        previous_m=1
        used=0
        assert active["seed"] is not None
        ev("seed",lambda:segments.start(active["seed"]))
        if mode=='diagnose' and not active['key'].startswith('warm-') and method=='utility':
            from graph_costs import collect
            collect(segments,rules,group,active['seed'],root/'costs'/(group+'.json'))
            segments.start(active['seed'])
        if control.get('probe',{}).get('type')=='plain':
            k=control['probe']['k'];piece(1,k,True)
        elif method.startswith("force") and method[5:].isdigit():
            k=int(method[5:])
            for v in range(1,k):
                piece(v,v+1,True)
        else:
            info=config['groups'][group]
            m=first_visit(info,method)
            if (method in config['v3'][group] and '4' in config['predictors'][config['v3'][group][method]['model']]['features']) or (method in ('v2','a1','a2') and info[method]['model']['cost']=='context'):
                rules.context.copy_(fb.seq_lens.reshape(-1)[0])
            while True:
                piece(previous_m,m,True)
                assert m<maximum
                answer=decision(group,method,used,m)
                if method!="specpp" or m!=1:active["actions"].append(answer)
                if answer>0:
                    assert max(config.get("kmin",{}).get(method,1),m)<=answer<=maximum,(method,m,answer)
                    piece(m,answer,True)
                    k=answer
                    break
                assert -6<=answer<=-1 and m-answer<maximum,(method,m,answer)
                previous_m,used,m=m,m,m-answer
        assert sum(active["bursts"])==k-1
        active["k"]=k
        d=segments.draft
        return (d._topk1_parents_prealloc[:1],d._topk1_score_indices_prealloc[:1],
                segments.tokens[:,:k].contiguous(),None)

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
        if control.get('capture_tokens'):control['mr_tokens']=info.draft_token
        if control.get('force') is not None:
            info.draft_token.copy_(info.draft_token.new_tensor(control['force']).view_as(info.draft_token))
        if checking:
            active["candidates"]=info.draft_token.tolist()
            active["verify_positions"]=info.positions.tolist()
        result=ev("target_verify",lambda:native_verify(self,batch,*a,**kw))
        if checking:
            import strict
            _,active['argmax'],active['ties']=strict.inspect_logits(result.logits_output.next_token_logits)
        if control.get('state'):
            control['logits']=result.logits_output.next_token_logits.clone()
            control['candidates']=info.draft_token.clone()
            control['positions']=info.positions.clone()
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
        split=not (method.startswith("fixed") or method=="hibana")
        seed_required=split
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
        audited=mode=="qualify" and method.startswith(("fixed","force")) and method[5:].isdigit()
        record["audit"]=audited and (len(records[req.rid])<2 or method in ("force1","force2","fixed1","fixed2"))
        request_trace=trace and not key.startswith("warm-")
        if request_trace and req.rid not in traced_requests:
            torch.cuda.cudart().cudaProfilerStart()
            traced_requests.add(req.rid)
        if request_trace:
            torch.cuda.nvtx.range_push(f"early/round/{group}/{method}")
        record["seed"]=seeds.get(req.rid)
        guard_ring(worker,batch)
        ring0=read_ring(worker,batch) if checking else None
        edge_begin=torch.cuda.Event(enable_timing=True) if profiling else None
        edge_end=torch.cuda.Event(enable_timing=True) if profiling else None
        if edge_begin is not None:
            edge_begin.record()
        if method=="dv":
            if 'fork_dv' in control:
                hist=control['fork_dv']
            else:
                hist=dv_history.get(req.rid,(.6,None))
                if req.rid in previous:
                    oldk,accepted=previous.pop(req.rid)
                    hist=update(hist,scalar(accepted[0])-1,oldk,alpha)
                    dv_history[req.rid]=hist
                    record['feedback_read']=1
            record.update(gamma=hist[0],smooth=hist[1])
        dep=maximum
        if method.startswith("fixed"):
            dep=int(method.removeprefix("fixed"))
        elif method=="hibana":
            h=hibana_feedback[req.rid]
            if req.rid in previous:
                k,accepted=previous.pop(req.rid)
                n=scalar(accepted[0])
                h.observe(k,n-1)
            dep=hibana(h.q,config["groups"][group]["utility"]["hibana_slope"],maximum)
            record["decisions"].append(0)
        record["k"]=dep
        select(worker,dep)
        try:
            out=native_forward(worker,batch,*a,**kw)
            used=record["k"]
            assert out.can_run_cuda_graph and out.speculative_num_draft_tokens==used+1
            assert attention.SPLITS==32 and attention.WIDTH==used+1
            assert worker.draft_worker.cuda_graph_runner_for_draft_extend.captured_req_width==used+1
            record["graph"]=True
            graph=worker.target_worker.model_runner.decode_cuda_graph_runner
            assert graph.raw_num_token==used+1
            assert sum(record["bursts"])==used-1
            if method=="hibana" or (method=="dv" and "fork_dv" not in control):
                previous[req.rid]=(used,out.accept_lens)
            if seed_required:
                i=(out.accept_lens.to(torch.int64)-1).reshape(-1)
                seeds[req.rid]=ext[used+1].index_select(0,i)
            if edge_end is not None:
                edge_end.record()
                record["edge"]=(edge_begin,edge_end)
            if checking:
                import strict
                n=int(out.accept_lens[0])
                after=read_ring(worker,batch)
                pos=record["verify_positions"][0]
                assert record["verify_positions"]==list(range(pos,pos+used+1))
                emitted=out.next_token_ids.reshape(-1)[:n].tolist()
                strict.validate(record["candidates"],emitted,record["argmax"])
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
            if log["method"]=="dv" and last is not None and last[1] is out.accept_lens:
                previous.pop(rid)
                dv_history[rid]=update(dv_history.get(rid,(.6,None)),accepted,last[0],alpha)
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

            dv_history.pop(rid,None)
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
    if os.getenv('ABL_MODE') in ('q4fork','q4cost'):
        from fork4 import attach
        attach(eagle,torch,root,control,forward,seeds,last_depth,config,guard_ring,state_hash)
    if os.getenv('ABL_MODE') in ('smoke','main','div','swap','cost','highref'):
        from fork_live import attach
        attach(eagle,torch,root,control,forward,seeds,last_depth,config,guard_ring,state_hash)


def request(engine,rid,ids,cap):
    opt=dict(temperature=0,top_k=1,top_p=1.,sampling_seed=1,max_new_tokens=cap,ignore_eos=os.getenv("ABL_MODE")=="stress",no_stop_trim=True)
    milestones={}
    pending=[4096,2048,1024,512,256]
    packets=[]
    start=perf_counter()
    first=None
    n0=0
    for packet in engine.generate(input_ids=ids,rid=rid,sampling_params=opt,stream=True):
        meta=packet["meta_info"]
        now=perf_counter()
        nq=meta["completion_tokens"]
        if first is None and nq:
            first=now
            n0=nq
        if nq and (not packets or nq!=packets[-1][0]):
            packets.append((nq,now))
        while pending and nq>=pending[-1]:
            milestones[str(pending.pop())]=(nq,now)
    end=perf_counter()
    out=packet["output_ids"]
    assert meta["id"]==rid and meta["prompt_tokens"]==len(ids) and meta["completion_tokens"]==len(out)
    assert first is not None and not meta.get("cached_tokens",0) and not meta.get("num_retractions",0)
    return dict(packets=packets,milestones=milestones,start=start,first_packet=first,end=end,ids=out,output_sha256=ids_hash(out),output_tokens=len(out),first_tokens=n0,
        ttft=first-start,seconds=end-start,decode_seconds=end-first,decode_tokens=len(out)-n0,
        finish=meta["finish_reason"],verify_count=meta.get("spec_verify_ct"))


def case_list(root,suite,panel):
    if suite=="diagnose":
        plan=read(root/"revisit.json")
        eligible=[c for c in plan["prompts"] if c["role"]=="development"]
        return plan,[min((c for c in eligible if c['group']==g and 100<=c['archived_output_tokens']<=900),
                         key=lambda c:(c['archived_output_tokens'],c['key'])) for g in DATASETS]
    plan=read(Path(os.environ["ABL_PANEL"])/"new-test.json")
    task=read(Path(os.environ['Q4_JOBS']))[os.environ['TASK']]
    assert task['device']==int(os.environ['DEVICE'])
    cases=[c for c in plan['prompts'] if c['key'] in task['keys']]
    assert len(cases)==len(task['keys'])
    assert all((c['role']=='dev')==(task['mode']=='dev') for c in cases)
    return plan,cases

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
    if raw.exists() and not fn.exists():
        raw.rename(raw.with_suffix(".orphan-"+str(perf_counter_ns())))
    if fn.exists():
        old=read(fn)
        assert (old['key'],old['rid'],old['limit'],old['repeat'])==(key,rid,int(os.environ['Q4_LIMIT']),rep)
        assert old['protocol']==os.environ['AUDIT_HASH'] and old['output_sha256']==ids_hash(old['ids'])
        assert old["input_sha256"]==case["input_sha256"] and old["method"]==method
        if method!="ar":
            assert old["rounds_sha256"]==file_hash(raw)
        return old
    ids=tokens[key]["input_ids"]
    assert len(ids)+4096+16<=40750 and ids_hash(ids)==case["input_sha256"]
    cap=int(os.environ['Q4_LIMIT'])
    result=request(engine,rid,ids,cap)
    result['limit']=cap
    if os.getenv('ABL_MODE')=='stress':
        assert result['output_tokens']==cap
        eos=[i+1 for i,x in enumerate(result['ids']) if x in (248044,248046)]
        result['first_eos']=eos[0] if eos else None
    info=engine.get_server_info()["internal_states"][0]["motivation"]
    result.update(protocol=os.environ['AUDIT_HASH'],key=key,group=g,method=method,repeat=rep,input_sha256=case["input_sha256"],rid=rid,
                  input_tokens=len(ids),torch_allocator=info.get("allocator"),graph_histogram=info["batch_histogram"])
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
    if os.environ['ABL_MODE']=='m1formal':
        refname=f"early:{g}:{key}:ar:0.json"
        ref=read(Path(os.environ['LAST'])/'out'/('ar32'+os.environ['DEVICE'])/'requests'/refname)
        if result["ids"]!=ref["ids"] or result["finish"]!=ref["finish"] or result["input_sha256"]!=ref["input_sha256"]:
            j=next((i for i,(x,y)in enumerate(zip(result['ids'],ref['ids']))if x!=y),min(len(ref['ids']),len(result['ids'])))
            write(out/(rid+".divergence.json"),dict(first=j,attempt=result))
            raise AssertionError(('A1 mismatch',rid,j))
    write(fn,result)
    print("EARLY_ONLINE",method,rep,key,result["output_tokens"],round(result["seconds"],3),
          result.get("graph_steps"),result.get("draft_steps"),flush=True)
    return result


def qualify(out,cases,M):
    check=[]
    for case in cases:
        for k in range(1,16):
            def rows(kind):
                return read(out/"rounds"/f"early:{case['group']}:{case['key']}:{kind}{k}:0.json")
            a,b=rows('fixed'),rows('force')
            assert len(a)==len(b)>=1
            fields=('ring_before','ring_after','verify_positions','candidates','raw_emitted','logits_sha256','committed_state_sha256')
            for i,(x,y) in enumerate(zip(a,b,strict=True)):
                for f in fields:
                    assert x.get(f)==y.get(f),(case['key'],k,i,f)
                if i<2:assert all(x.get(f) for f in fields)
            check.append(dict(key=case['key'],k=k,identical_rounds=len(a),state_hash_checks=2))
    write(out/'native-vs-segmented.json',dict(passed=True,compared=check))

def cli():
    import runner
    import sglang
    import torch
    import triton
    from sglang.srt.server_args import ServerArgs

    p=ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("--suite",choices=("qualify","diagnose","online","ar"),required=True)
    p.add_argument("--tuning",type=Path)
    p.add_argument("--panel",choices=("primary","confirmation","all"),default="all")
    p.add_argument("--repeat",type=int)
    args=p.parse_args()
    root=Path(os.environ["MOTIVATION_ROOT"])
    out=args.out.resolve()
    for name in ("requests","rounds"):
        (out/name).mkdir(parents=True,exist_ok=True)
    plan,cases=case_list(root,args.suite,args.panel)
    taskcfg=read(Path(os.environ['Q4_JOBS']))[os.environ['TASK']]
    task_cfg=taskcfg.get('actual',{})
    band=taskcfg['band']
    assert set(taskcfg["keys"])<=set(read(Path(os.environ["ABL_PANEL"])/"folds.json"))
    tokens=read(root/"input-tokens.json" if args.suite=="diagnose" else Path(os.environ["ABL_PANEL"])/"input-tokens.json")
    if args.suite in ("online","ar"):
        assert read(Path(os.environ['Q4_JOBS']))[os.environ["TASK"]]["rep"]==args.repeat
    assert args.tuning
    cfg=read(args.tuning)
    M=cfg["cap"]
    assert M in (7,15)
    if (out/"controller.json").exists():assert read(out/"controller.json")==cfg
    else:write(out/"controller.json",cfg)
    archive=plan["archived_manifest"]
    options=SimpleNamespace(config="A" if args.suite=="ar" else "B-Replay",eager=False,batch=1,
                            port=46342+int(os.environ["DEVICE"]),mem_fraction=.94,phase="speed")
    ref=archive["argv"]
    capacity=int(ref[ref.index("--context-length")+1])
    argv=runner.flags(options,Path(os.environ["M"]),capacity,capacity+32,4096)
    if args.suite=="ar":
        argv+=["--enable-linear-replayssm","--linear-replayssm-cache-len","32"]
    else:
        argv[argv.index("--speculative-num-steps")+1]=str(M)
        argv[argv.index("--speculative-num-draft-tokens")+1]=str(M+1)
        argv[argv.index("--linear-replayssm-cache-len")+1]=str(2*(M+1))
    argv += ["--encoder-bootstrap-port",str(46490+int(os.environ["DEVICE"]))]
    parser=ArgumentParser()
    ServerArgs.add_cli_args(parser)
    parsed=ServerArgs.from_cli_args(parser.parse_args(argv))
    gpu=torch.cuda.get_device_properties(0)
    assert torch.cuda.device_count()==1 and gpu.name==archive["gpu"]
    uuid="GPU-"+str(gpu.uuid).removeprefix("GPU-")
    assert uuid==os.environ["MOTIVATION_GPU"]==os.environ["EXT_GPU_UUID"]
    cap={"qualify":int(os.environ.get("QUAL_CAP","64")),"diagnose":384}.get(args.suite,CAP)
    reps=[args.repeat] if args.repeat is not None else ([0] if args.suite in ("qualify","diagnose") else [0,1,2])
    phase=os.environ['ABL_MODE']
    def methods_in(g):
        if args.suite=='ar':return ['ar']
        ms=cfg['methods'][g]
        if args.suite=='diagnose':return cfg['methods'][g]
        if args.suite=='qualify':
            return list(dict.fromkeys(['force'+str(k) for k in range(1,16)]+['fixed'+str(k) for k in range(1,16)]+ms))
        if phase=='hi':return ms
        if phase=='gp':return [m for m in cfg['mr_qa'] if m!='ar']
        if phase=='cost':return ['v3']
        if phase=='div':return ['lean','svip-tuned']
        return cfg['mr_refs']
    methods=sorted(set(m for g in DATASETS for m in methods_in(g)))
    jobs=[(c,m,rep) for rep in reps for c,m in order_of(cases,methods,rep) if m in methods_in(c["group"])]
    phase=os.getenv("ABL_MODE")
    if args.suite=='online':
        order=lambda word:sha256(('446|'+word).encode()).digest()
        jobs=[]
        for c in sorted(cases,key=lambda x:order(phase+x['key'])):
            mm=sorted(methods_in(c['group']),key=lambda a:order(c['key']+a))
            if args.repeat:mm=mm[1:]+mm[:1]
            for method in mm:jobs.append((c,method,args.repeat))
        if phase=='smoke':cap=96
    ring=2*(M+1)
    if phase=='hi':
        jobs=[]
        for c in sorted(cases,key=lambda x:order(str(args.repeat)+phase+x['key'])):
            actual=set(task_cfg[c['key']].values())
            assert actual<=set(cfg['methods'][c['group']])
            for m in sorted(actual,key=lambda m:order(str(args.repeat)+c["key"]+m)):
                jobs.append((c,m,args.repeat))
    bykey={q['key']:q for q in cases}
    jobs=[(bykey[k],m,args.repeat) for k,m in taskcfg['jobs']]
    methods=taskcfg['methods']
    assert jobs and len(cases)==len({c['key']for c,m,r in jobs})
    manifest=dict(argv=argv,suite=args.suite,methods=list(methods),repeats=reps,cap=int(os.environ['Q4_LIMIT']),panel=args.panel,
        cases=[dict(key=c["key"],input_sha256=c["input_sha256"],group=c["group"]) for c in cases],
        gpu=gpu.name,gpu_uuid=uuid,source_gpu=archive["gpu_uuid"],kmax=M,per_group={g:methods for g in DATASETS},model=archive["model"],controller=file_hash(out/"controller.json"),
        sglang=sglang.__version__,torch=torch.__version__,cuda=torch.version.cuda,triton=triton.__version__,
        code_sha256=file_hash(Path(__file__)),natural_stop=os.getenv("ABL_MODE")!="stress",seed=1,ring=ring,
        hibana_feedback_sha256=file_hash(Path(__file__).with_name("hibana_feedback.py")))
    manifest.update(p0=dict(fix='aligned2',stage=os.environ['ABL_MODE'],device=int(os.environ['DEVICE'])))
    manifest['limits']={c['key']+':'+m:int(os.environ['Q4_LIMIT']) for c,m,r in jobs}
    manifest.update(protocol=os.environ['AUDIT_HASH'],executions=[[c['key'],m,r] for c,m,r in jobs],schedule=os.environ.get('TASK'),dispatch=file_hash(Path(__file__).with_name('dispatch3.py')),policy=file_hash(Path(__file__).with_name('decide3.py')),features=file_hash(Path(__file__).with_name('predict3.py')))
    if (out/"manifest.json").exists():
        assert read(out/"manifest.json")==manifest
    else:
        write(out/"manifest.json",manifest)
    os.environ.update(EARLY_ONLINE_OUT=str(out),EARLY_ONLINE_MODE=args.suite,
                      MOTIVATION_CONFIG="A" if args.suite=="ar" else "B-Replay")
    if args.suite=="ar":
        runner.install()
        setup_p0(True)
    else:
        install()
    done,thread,device_memory=runner.peak_monitor()
    e=None
    try:
        e=sglang.Engine(server_args=parsed)
        physical=e.get_server_info()["internal_states"][0]["motivation"]
        write(out/"physical.json",physical)
        assert sglang.__version__=="0.5.19"
        assert physical["buffers"]["temporal"]["dtype"]=="torch.float32"
        assert physical["ring_length"]==ring and physical["state_kv_dtype"]=="torch.bfloat16"
        for g in dict.fromkeys(q['group'] for q in cases):
            warm=tokens[{'speed8':'v3-speed8-109','speed32':'he-speed32-28'}[g]]
            for method in methods:
                if method.startswith('svip-h') and method not in cfg['methods'][g]:continue
                if args.suite=="qualify":
                    print("EARLY_WARM",g,method,flush=True)
                request(e,f"early:{g}:warm-{g}:{method}:0",warm["input_ids"][:256],16)
                e.get_server_info()
            if phase!='p1check':
                method=next(m for m in methods if m in cfg['methods'][g])
                request(e,f"early:{g}:warm-long-{g}:{method}:0",warm["input_ids"],16)
                e.get_server_info()
        for c,m,rep in jobs:
            receipt(e,c,m,rep,tokens,out,cap)
        if args.suite=='qualify':
            qualify(out,cases,M)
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
        setup_p0(True)
    else:
        install()
elif __name__=="__main__":
    cli()
