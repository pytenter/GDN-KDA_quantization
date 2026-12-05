"""Transactional W16 state for SGLang's batch-one, linear (top-k 1) target verifier."""
from copy import copy
from dataclasses import replace
import json
import os
from pathlib import Path
import torch
from mixed import Partitions, ValueBasis, pack, sylvester
from study import save_json

KIND=os.environ["STAGE0_MODEL"]
DEPTH=4
MANAGER=None
ACTIVE=None


def note(name,data):
    directory=Path(os.environ["STAGE0_SPEC_EVIDENCE"])
    directory.mkdir(parents=True,exist_ok=True)
    save_json(directory/name,data)


def recording():
    return os.environ.get("STAGE0_SPEC_AUDIT")=="1" and (Path(os.environ["STAGE0_SPEC_EVIDENCE"])/"record").is_file()


def write_logits(first,logits):
    import numpy as np
    arr=logits.detach().float().contiguous().cpu().numpy()
    assert arr.ndim==2 and np.isfinite(arr).all()
    f=Path(os.environ["STAGE0_SPEC_EVIDENCE"])/f"logits-{first:04d}.npy"
    with f.open("xb") as stream:np.save(stream,arr,allow_pickle=False)


class Layer:
    def __init__(self,heads,H):
        self.heads=heads
        part=Partitions.make((heads,128,128),"col" if KIND=="gdn" else "row_r",
                             torch.empty((heads,0),device="cuda",dtype=torch.long))
        self.basis=ValueBasis("H",H)
        if KIND=="gdn":
            from gdn_window import GdnWindow
            self.codec=GdnWindow(part,"H",H)
        else:
            from kda_window import KdaWindow
            self.codec=KdaWindow(part,self.basis)
        self.part=part
        self.packed=pack(torch.zeros((heads,128,128),device="cuda"),part)
        self.codec.packed=self.packed
        self.live=dict(codes=self.packed.codes,scale=self.packed.scale,**{
            k:getattr(self.codec.window,k) for k in ("keys","deltas","decays","clock")})
        self.staged={}
        self.candidates=[]
        self.audit_inputs=None
        if os.environ["STAGE0_SPEC_ON"]=="1":
            self.staged={n:t.new_empty((DEPTH,*t.shape)) for n,t in self.live.items()}
            for j in range(DEPTH):
                fields={n:t[j] for n,t in self.staged.items()}
                codec=copy(self.codec)
                codec.window=copy(self.codec.window)
                for name in ("keys","deltas","decays","clock"):
                    setattr(codec.window,name,fields[name])
                codec.packed=replace(self.packed,codes=fields["codes"],scale=fields["scale"])
                self.candidates.append((codec,fields))

    def prefill(self,fn,dispatcher,kw):
        state=torch.zeros((1,self.heads,128,128),device="cuda",dtype=torch.float32)
        assert kw["cache_indices"].numel()==1 and not kw.get("return_intermediate_states",False)
        kw=dict(kw,ssm_states=state,cache_indices=torch.zeros_like(kw["cache_indices"]))
        if KIND=="kda":kw["v"]=self.basis.encode_vector(kw["v"]).to(kw["v"].dtype).contiguous()
        result=fn(dispatcher,**kw)
        if KIND=="gdn":
            self.codec.packed=None
            self.codec.prefill(state)
            p=self.codec.packed
        else:
            self.codec.window.reset()
            p=pack(state[0].transpose(-1,-2),self.part)
            if isinstance(result,tuple):result=(self.basis.decode_vector(result[0]).to(result[0].dtype),)+result[1:]
            else:result=self.basis.decode_vector(result).to(result.dtype)
        self.live["codes"].copy_(p.codes)
        self.live["scale"].copy_(p.scale)
        self.codec.packed=self.packed
        return result

    def step(self,codec,kw):
        if KIND=="gdn":
            return codec.decode(kw["mixed_qkv"],kw["a"],kw["b"],kw["A_log"],kw["dt_bias"])
        return codec.step(codec.packed,kw)

    def verify(self,kw):
        q,k,v=kw["q"],kw["k"],kw["v"]
        assert q.ndim==4 and q.shape[0]==1 and q.shape[1]==DEPTH
        parent=kw.get("retrieve_parent_token")
        if parent is not None:
            ids=parent.reshape(-1)
            assert ids.numel()==DEPTH
            torch._assert_async(torch.all(ids[1:]==torch.arange(DEPTH-1,device=ids.device,dtype=ids.dtype)),
                                "nonlinear draft ancestry is outside the stage-0 protocol")
        raw=torch.cat([x.reshape(DEPTH,-1) for x in (q,k,v)],dim=-1)
        a,b=kw["a"].reshape(DEPTH,-1),kw["b"].reshape(DEPTH,-1)
        source=self.live
        outputs=[]
        for j,(codec,fields) in enumerate(self.candidates):
            for n in fields:
                fields[n].copy_(source[n])
            row=dict(mixed_qkv=raw[j:j+1],a=a[j:j+1],b=b[j:j+1],A_log=kw["A_log"],dt_bias=kw["dt_bias"],
                     num_v_heads=self.heads,head_v_dim=128,scale=128**-.5,lower_bound=kw.get("lower_bound"))
            outputs.append(self.step(codec,row))
            source=fields
        result=torch.cat(outputs,dim=1)
        if os.environ.get("STAGE0_SPEC_AUDIT")=="1":
            if self.audit_inputs is None:
                self.audit_inputs=[torch.empty_like(x) for x in (raw,a,b,result)]
            for dest,x in zip(self.audit_inputs,(raw,a,b,result)):
                dest.copy_(x)
            self.audit_params=(kw["A_log"],kw["dt_bias"],kw.get("lower_bound"))
        return result

    def branch_test(self):
        # Replay actual model inputs one at a time. Simulate every possible
        # accepted prefix and restore the live state before the genuine commit.
        original={n:t.clone() for n,t in self.live.items()}
        raw,a,b,expected_output=self.audit_inputs
        loga,bias,lower=self.audit_params
        try:
            for j in range(DEPTH):
                args=dict(mixed_qkv=raw[j:j+1],a=a[j:j+1],b=b[j:j+1],A_log=loga,dt_bias=bias,
                          scale=128**-.5,lower_bound=lower,num_v_heads=self.heads,head_v_dim=128)
                out=self.step(self.codec,args)
                assert torch.equal(out,expected_output[:,j:j+1])
                serial={n:t.clone() for n,t in self.live.items()}
                for n,t in self.live.items():t.copy_(original[n])
                self.commit(torch.tensor([j],device="cuda",dtype=torch.int64))
                for n,t in self.live.items():assert torch.equal(t,serial[n]),(j,n)
        finally:
            for n,t in self.live.items():t.copy_(original[n])

    def commit(self,index):
        # A single request and a straight draft chain make the accepted step a direct index.
        for n,v in self.live.items():
            chosen=torch.index_select(self.staged[n],0,index.clamp_min(0)).squeeze(0)
            v.copy_(torch.where(index[0]>=0,chosen,v))


class Manager:
    def __init__(self,runner):
        from plans import assets
        self.pool=runner.req_to_token_pool
        cache=self.pool.mamba_pool
        data=cache.mamba_cache
        fields={}
        for key in ("temporal","intermediate_ssm"):
            t=getattr(data,key,None)
            if t is not None:fields[key]=t.new_empty((*t.shape[:-3],0,0,0))
        assert "temporal" in fields and all(x is None for k,x in vars(data).items() if k.startswith("replayssm"))
        cache.mamba_cache=replace(data,**fields)
        heads=32 if KIND=="gdn" else 16
        H=sylvester(128,"cuda")
        self.layers={int(i):Layer(heads,H) for i in assets(KIND)}
        self.commits=0
        note("bound.json",dict(gpu=os.environ["CUDA_VISIBLE_DEVICES"],layers=len(self.layers),
              speculative=os.environ["STAGE0_SPEC_ON"]=="1",backend="strict SGLang target verifier, linear chain",
              native_dense_bytes=sum(t.untyped_storage().nbytes() for t in fields.values()),
              stage_slots=DEPTH if os.environ["STAGE0_SPEC_ON"]=="1" else 0))
        self.rounds=[]
        self.runner=runner
        self.pending_logits=None
        self.boundary_audited=False


def install():
    global MANAGER
    if getattr(install,"installed",False):return
    install.installed=True
    from sglang.srt.model_executor.model_runner import ModelRunner
    if KIND=="gdn":
        from sglang.srt.layers.attention.linear.gdn_backend import GDNAttnBackend as Backend,GDNKernelDispatcher as Dispatcher
    else:
        from sglang.srt.layers.attention.linear.kda_backend import KDAAttnBackend as Backend,KDAKernelDispatcher as Dispatcher
        # The parent's verified SM86 prefill scan tile, applied identically to off/on.
        from sglang.kernels.ops.attention.fla import kda
        tuner=kda.kda_gate_chunk_cumsum_vector_kernel.fn
        configs=[c for c in tuner.configs if c.kwargs=={"BS":32} and c.num_warps==4 and c.num_stages==3]
        assert len(configs)==1
        tuner.configs=configs
        initialize_model=ModelRunner.initialize
        def initialize_sm86(runner,*args,**kwargs):
            import host55_router
            host55_router.install()
            return initialize_model(runner,*args,**kwargs)
        ModelRunner.initialize=initialize_sm86
        for name in ("_can_run_fused_chain_verify","_can_run_dspark_cutedsl_mtp"):
            if hasattr(Backend,name):
                original=getattr(Backend,name)
                def fallback(self,*args,_fn=original,**kwargs):
                    if MANAGER is not None and self.req_to_token_pool is MANAGER.pool:return False
                    return _fn(self,*args,**kwargs)
                setattr(Backend,name,fallback)
    initialize=ModelRunner.init_cuda_graphs
    def capture(runner,*args,**kwargs):
        global MANAGER
        if not runner.is_draft_worker:
            if MANAGER is None:MANAGER=Manager(runner)
            assert runner.req_to_token_pool is MANAGER.pool
        return initialize(runner,*args,**kwargs)
    ModelRunner.init_cuda_graphs=capture
    for name in ("forward_extend","forward_decode"):
        fn=getattr(Backend,name)
        def stage(self,layer,forward_batch,*args,_fn=fn,**kwargs):
            global ACTIVE
            before=ACTIVE
            ACTIVE=MANAGER.layers[int(layer.layer_id)] if MANAGER and self.req_to_token_pool is MANAGER.pool else None
            if ACTIVE is not None:
                MANAGER.slot_indices=self.forward_metadata.mamba_cache_indices[:1]
            try:return _fn(self,layer,forward_batch,*args,**kwargs)
            finally:ACTIVE=before
        setattr(Backend,name,stage)
    for name in ("extend","packed_decode","target_verify"):
        fn=getattr(Dispatcher,name)
        def dispatch(self,*args,_name=name,_fn=fn,**kw):
            if ACTIVE is None:return _fn(self,*args,**kw)
            assert not args
            if _name=="extend":return ACTIVE.prefill(_fn,self,kw)
            if _name=="target_verify":return ACTIVE.verify(kw)
            return ACTIVE.step(ACTIVE.codec,kw)
        setattr(Dispatcher,name,dispatch)
    import sglang.srt.layers.attention.hybrid_linear_attn_backend as hybrid
    original=hybrid.HybridLinearAttnBackend.update_mamba_state_after_mtp_verify
    def accept(self,last_correct_step_indices,mamba_track_indices,mamba_steps_to_track,model,req_pool_indices=None):
        if MANAGER is None or self.linear_attn_backend.req_to_token_pool is not MANAGER.pool:
            return original(self,last_correct_step_indices,mamba_track_indices,mamba_steps_to_track,model,req_pool_indices)
        assert mamba_track_indices is None and mamba_steps_to_track is None and last_correct_step_indices.numel()==1
        index=last_correct_step_indices.to(torch.int64).reshape(1)
        if recording():
            before=int(next(iter(MANAGER.layers.values())).live["clock"].item())
            if not MANAGER.boundary_audited and before%16+DEPTH>=16:
                for layer in MANAGER.layers.values():layer.branch_test()
                MANAGER.boundary_audited=True
                note("prefix-branches.json",dict(start=before,accepted_input_lengths=[1,2,3,4],
                     layers=len(MANAGER.layers),next_outputs_and_all_packed_fields_exact=True))
        caches=MANAGER.pool.get_speculative_mamba2_params_all_layers()
        slot=self.linear_attn_backend.forward_metadata.mamba_cache_indices[:1]
        for conv,scratch in zip(caches.conv,caches.intermediate_conv_window):
            hybrid.fused_conv_window_scatter_with_mask(conv,scratch,slot,last_correct_step_indices)
        for layer in MANAGER.layers.values():layer.commit(index)
        MANAGER.commits+=1
        # Only diagnostic runs synchronize for transaction receipts; measured runs use engine counters.
        if recording():
            n=int(index.item())+1
            assert 1<=n<=DEPTH
            clocks=[int(l.live["clock"].item()) for l in MANAGER.layers.values()]
            assert len(set(clocks))==1 and clocks[0]==before+n
            assert MANAGER.pending_logits is not None
            write_logits(before+1,MANAGER.pending_logits[:n])
            MANAGER.pending_logits=None
            save_conv(MANAGER,clocks[0],slot)
            MANAGER.rounds.append(dict(accepted_drafts=n-1,committed=n,clock=clocks[0]))
            note("rounds.json",dict(rounds=MANAGER.rounds))
    hybrid.HybridLinearAttnBackend.update_mamba_state_after_mtp_verify=accept
    forward=ModelRunner.forward
    def observe(runner,forward_batch,*args,**kwargs):
        result=forward(runner,forward_batch,*args,**kwargs)
        if MANAGER and runner is MANAGER.runner and recording() and not forward_batch.forward_mode.is_idle():
            logits=result.logits_output.next_token_logits
            if forward_batch.forward_mode.is_target_verify():
                assert logits.shape[0]==DEPTH
                MANAGER.pending_logits=logits.clone()
            else:
                step=int(next(iter(MANAGER.layers.values())).live["clock"].item())
                write_logits(step,logits[-1:])
                save_conv(MANAGER,step,MANAGER.slot_indices)
        return result
    ModelRunner.forward=observe


def save_conv(manager,step,slots):
    import numpy as np
    f=Path(os.environ["STAGE0_SPEC_EVIDENCE"])/f"conv-{step:04d}.npz"
    states=manager.pool.mamba_pool.mamba_cache.conv
    with f.open("xb") as output:
        np.savez(output,**{str(i):x.index_select(1,slots.long()).detach().float().cpu().numpy()
                          for i,x in enumerate(states)})
