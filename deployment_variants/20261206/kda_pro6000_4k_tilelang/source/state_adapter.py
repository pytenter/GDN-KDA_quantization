"""Transactional per-request W16 checkpoints for SGLang GDN and KDA."""
from dataclasses import replace
from functools import partial
from pathlib import Path
import os
import json
import weakref

import torch

from gdn_slots import Store

DEPTH = 4
MODEL = os.environ["PRO_MODEL"]
ORDINARY_READOUT = os.getenv("PRO_KDA_ORDINARY_STEP", "dense")
if MODEL == "kda":
    if ORDINARY_READOUT == "dense":
        from kda_slots_base import KdaStore as Store
    else:
        from kda_slots import KdaStore
        Store = partial(KdaStore, readout=ORDINARY_READOUT)
    HEADS, RECURRENT, LAYERS = 16, 18, 24
else:
    HEADS, RECURRENT, LAYERS = 32, 24, 32
MANAGER = None
ACTIVE = None
PROMPTS = {}


def record(name,obj):
    out = Path(os.environ["GDN_EVIDENCE"]) / name
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2)+"\n")
    tmp.replace(out)


class Layer:
    def __init__(self, slots, batch, spec):
        assert MODEL != "kda" or ORDINARY_READOUT == "dense" or not spec
        self.live = Store(slots,HEADS)
        self.staged = Store(DEPTH*batch,HEADS) if spec else None
        self.stage_rows = torch.arange(batch,device="cuda",dtype=torch.int32)
        self.capacity = batch
        self.prefill_states = {}

    def prefill(self, op, dispatcher, kw, context):
        if MODEL == "kda":
            kw = dict(kw, v=kw["v"].contiguous())
        active, prefixes, lengths, goals = context
        count=len(active)
        dense = torch.empty((count,HEADS,128,128),device="cuda",dtype=torch.float32)
        for i,slot in enumerate(active):
            prefix=prefixes[i]
            if prefix == 0:
                dense[i].zero_()
                self.prefill_states.pop(slot,None)
            else:
                last_end,state=self.prefill_states.pop(slot)
                assert last_end == prefix
                dense[i].copy_(state)
        cuda_slots=kw["cache_indices"]
        assert cuda_slots.numel()==count and not kw.get("return_intermediate_states",False)
        output=op(dispatcher,**dict(kw,ssm_states=dense,cache_indices=self.stage_rows[:count].to(cuda_slots.dtype)))
        finished=[]
        for i,slot in enumerate(active):
            end=prefixes[i]+lengths[i]
            assert end<=goals[i]
            if end==goals[i]:
                finished.append(i)
            else:
                self.prefill_states[slot]=(end,dense[i].clone())
        if finished:
            indices=torch.tensor(finished,device="cuda",dtype=torch.long)
            self.live.pack(dense.index_select(0,indices),cuda_slots[indices])
        return output

    def verify(self,kw):
        q,k,v=kw["q"],kw["k"],kw["v"]
        assert q.ndim==4 and q.shape[0]==1 and q.shape[1]%DEPTH==0
        b=q.shape[1]//DEPTH
        slots=kw["cache_indices"][:b]
        assert slots.numel()==b and b <= self.capacity
        parent=kw.get("retrieve_parent_token")
        if parent is not None:
            parents=parent.reshape(b,DEPTH)
            linear=(parents[:,1:]==torch.arange(DEPTH-1,device=q.device,dtype=parents.dtype)).all(dim=-1)
            torch._assert_async((linear | (slots<=0)).all(),"Only top-1 contiguous candidate chains supported")
        mixed=torch.cat([x.reshape(b,DEPTH,-1) for x in (q,k,v)],dim=-1)
        gates_a,gates_b=(kw[name].reshape(b,DEPTH,-1) for name in ("a","b"))
        states=self.stage_rows[:b]
        src=torch.where(slots>0,slots,-1)
        output=[]
        for j in range(DEPTH):
            dest=torch.where(slots>0,states+self.capacity*j,-1)
            self.staged.copy_from(self.live if j==0 else self.staged,dest,src)
            values=dict(mixed_qkv=mixed[:,j],a=gates_a[:,j],b=gates_b[:,j],
                        A_log=kw["A_log"],dt_bias=kw["dt_bias"],
                        scale=128**-.5,lower_bound=kw.get("lower_bound"))
            output.append(self.staged.step(values,dest))
            src=dest
        return torch.stack(output,2).reshape(1,b*DEPTH,HEADS,128)

    def commit(self,slots,index):
        b=index.numel()
        assert slots.numel()==b
        dest=torch.where((index>=0)&(slots>0),slots,-1)
        src=self.stage_rows[:b]+index.to(torch.int32)*self.capacity
        self.live.copy_from(self.staged,dest,src)


class Model:
    def __init__(self,runner,batch,spec):
        self.runner=runner
        self.pool=runner.req_to_token_pool
        cache=self.pool.mamba_pool
        native=cache.mamba_cache
        original=native.temporal
        assert original.ndim==5 and original.shape[0]==RECURRENT
        slots=original.shape[1]
        assert slots>batch and original.shape[-3:]==(HEADS,128,128)
        replacement={}
        for name in ("temporal","intermediate_ssm"):
            tensor=getattr(native,name,None)
            if tensor is not None:
                replacement[name]=tensor.new_empty((*tensor.shape[:-3],0,0,0))
        cache.mamba_cache=replace(native,**replacement)
        layer_ids=range(LAYERS)
        self.layers={idx:Layer(slots,batch,spec) for idx in layer_ids if idx%4!=3}
        self.cached_prefill=None
        record("states.json",dict(precision="rank4 int8 W16",layers=list(self.layers),slots=slots,
           ordinary_step=ORDINARY_READOUT if MODEL == "kda" else None,
           window=16, rank=4, dimensions="V,K", stage_slots=DEPTH*batch if spec else 0,original_dense_reservation=original.numel()*original.element_size(),
           native_dense_after_bind=0,persistent=self.layers[0].live.receipt(),
           staging=self.layers[0].staged.receipt() if spec else None))

    def prefill_context(self,backend,forward_batch):
        if self.cached_prefill and self.cached_prefill[0]() is forward_batch:
            return self.cached_prefill[1]
        requests=forward_batch.req_pool_indices.tolist()
        slots=backend.forward_metadata.mamba_cache_indices[:len(requests)].tolist()
        prefixes=forward_batch.extend_prefix_lens_cpu
        lens=forward_batch.extend_seq_lens_cpu
        # Metadata may include graph padding in steady decode, but these are
        # eager prefill requests and must resolve to real prompt lengths.
        goals=[PROMPTS[r] for r in requests]
        assert len(requests)==len(slots)==len(prefixes)==len(lens) and min(slots)>0
        context=slots,prefixes,lens,goals
        self.cached_prefill=(weakref.ref(forward_batch),context)
        return context


def bind_lq(max_batch,spec):
    from sglang.srt.model_executor.model_runner import ModelRunner
    if MODEL == "gdn":
        from sglang.srt.layers.attention.linear.gdn_backend import GDNAttnBackend as Backend, GDNKernelDispatcher as Dispatcher
    else:
        from sglang.srt.layers.attention.linear.kda_backend import KDAAttnBackend as Backend, KDAKernelDispatcher as Dispatcher
        for name in ("_can_run_fused_chain_verify", "_can_run_dspark_cutedsl_mtp"):
            original = getattr(Backend, name)
            def guard(self, *args, _original=original, **kwargs):
                if MANAGER is not None and self.req_to_token_pool is MANAGER.pool:
                    return False
                return _original(self, *args, **kwargs)
            setattr(Backend, name, guard)
    from sglang.srt.layers.attention import hybrid_linear_attn_backend as hybrid

    graph=ModelRunner.init_cuda_graphs
    def setup(self,*args,**kwargs):
        global MANAGER
        if not self.is_draft_worker:
            MANAGER=Model(self,max_batch,spec)
        return graph(self,*args,**kwargs)
    ModelRunner.init_cuda_graphs=setup

    for name in ("forward_extend","forward_decode"):
        original=getattr(Backend,name)
        def selected(backend,layer,forward_batch,*args,_op=original,**kwargs):
            global ACTIVE
            if not MANAGER or MANAGER.pool is not backend.req_to_token_pool:
                return _op(backend,layer,forward_batch,*args,**kwargs)
            previous=ACTIVE
            ACTIVE=(MANAGER.layers[int(layer.layer_id)],backend,forward_batch)
            try:
                return _op(backend,layer,forward_batch,*args,**kwargs)
            finally:
                ACTIVE=previous
        setattr(Backend,name,selected)
    for name in ("extend","packed_decode","target_verify","decode"):
        if not hasattr(Dispatcher, name):
            continue
        base=getattr(Dispatcher,name)
        def dispatch(self,*args,_base=base,_name=name,**kw):
            if ACTIVE is None:
                return _base(self,*args,**kw)
            assert not args
            layer,backend,forward_batch=ACTIVE
            if _name=="extend":
                return layer.prefill(_base,self,kw,MANAGER.prefill_context(backend,forward_batch))
            if _name=="target_verify":
                return layer.verify(kw)
            indices=kw["cache_indices"] if "cache_indices" in kw else backend.forward_metadata.mamba_cache_indices
            if _name == "decode":
                assert MODEL == "kda"
                kw = dict(kw, mixed_qkv=torch.cat(
                    [kw[name].reshape(indices.numel(), -1) for name in ("q", "k", "v")], dim=-1
                ), scale=128**-.5)
            return layer.live.step(kw,torch.where(indices>0,indices,-1))
        setattr(Dispatcher,name,dispatch)
    commit=hybrid.HybridLinearAttnBackend.update_mamba_state_after_mtp_verify
    def accept(self,last_correct_step_indices,mamba_track_indices,mamba_steps_to_track,model,req_pool_indices=None):
        if not MANAGER or self.linear_attn_backend.req_to_token_pool is not MANAGER.pool:
            return commit(self,last_correct_step_indices,mamba_track_indices,mamba_steps_to_track,
                          model,req_pool_indices)
        assert mamba_track_indices is None and mamba_steps_to_track is None
        index=last_correct_step_indices
        assert index.ndim==1
        slots=self.linear_attn_backend.forward_metadata.mamba_cache_indices[:index.numel()]
        torch._assert_async((index<DEPTH).all(),"Invalid accepted recurrent prefix")
        cache=MANAGER.pool.get_speculative_mamba2_params_all_layers()
        for dest,src in zip(cache.conv,cache.intermediate_conv_window):
            hybrid.fused_conv_window_scatter_with_mask(dest,src,slots,index)
        for layer in MANAGER.layers.values():
            layer.commit(slots,index)
    if spec:
        hybrid.HybridLinearAttnBackend.update_mamba_state_after_mtp_verify=accept


def bind_fp():
    from sglang.srt.model_executor.model_runner import ModelRunner
    graph=ModelRunner.init_cuda_graphs
    def setup(self,*args,**kwargs):
        if not self.is_draft_worker:
            state=self.req_to_token_pool.mamba_pool.mamba_cache.temporal
            assert state.dtype == torch.float32 and state.shape[0]==RECURRENT and state.shape[-3:]==(HEADS,128,128)
            record("states.json",dict(precision="native fp32",layers=[i for i in range(LAYERS) if i%4!=3],
                   shape=list(state.shape),dtype=str(state.dtype),
                   native_dense_bytes=state.numel()*state.element_size()))
        return graph(self,*args,**kwargs)
    ModelRunner.init_cuda_graphs=setup
