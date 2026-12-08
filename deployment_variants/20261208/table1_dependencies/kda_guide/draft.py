"""Hooks for the single draft MLA. All target attention backends retain their original code."""
import os
from pathlib import Path
from budget import BUDGET

def install():
    if os.environ["RIFT_ARM"] == "A":
        return
    import torch
    import numpy as np
    from sglang.srt.layers.attention.triton_backend import TritonAttnBackend as Backend, TritonMultiStepDraftBackend as Multi
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.speculative.eagle_worker_v2 import EagleDraftWorker as Worker
    from study import save_json
    folder=Path(os.environ["STAGE0_SPEC_EVIDENCE"])
    audit=os.environ["RIFT_ACTION"]=="gate"
    arm=os.environ["RIFT_ARM"]
    from sparse import Selection
    selector=Selection(arm,audit,os.environ["RIFT_ACTION"]=="profile",folder)
    stored={}
    meta={}
    slot=["prefill"]
    logits={}
    original=Multi.__init__
    def multi(self,*args,**kwargs):
        original(self,*args,**kwargs)
        for i,attn in enumerate(self.attn_backends):
            attn._rift_suffix=i+1
    Multi.__init__=multi
    def describe(backend,q,layer,fb,path):
        slot[0]=path
        if path in meta:return
        kb=backend.token_to_kv_pool.get_key_buffer(layer.layer_id)
        vb=backend.token_to_kv_pool.get_value_buffer(layer.layer_id)
        meta[path]=dict(layer=layer.layer_id,key_shape=list(kb.shape),value_shape=list(vb.shape),
                        key_dtype=str(kb.dtype),value_dtype=str(vb.dtype),q_dtype=str(q.dtype),
                        q_head_dim=layer.qk_head_dim,query_heads=layer.tp_q_head_num,
                        key_ptr=kb.data_ptr(),value_ptr=vb.data_ptr(),page_size=backend.page_size,
                        original_kv_pool=type(backend.token_to_kv_pool).__name__,
                        writes="out_cache_loc",scaling=float(layer.scaling),deterministic=backend.enable_deterministic)
    for method in ("forward_decode","_forward_extend_unified"):
        original_op=getattr(Backend,method)
        def call(self,*args,_fn=original_op,_name=method,**kwargs):
            if not self.is_draft_runner: return _fn(self,*args,**kwargs)
            if _name=="forward_decode":
                q,k,v,layer,fb=args[:5]
                path="decode"+str(getattr(self,"_rift_suffix",0))
            else:
                q,o,layer,fb=args[:4]
                path="extend" if fb.forward_mode.is_draft_extend_v2() else "prefill"
            describe(self,q,layer,fb,path)
            return selector.dispatch(_fn,self,args,kwargs,q,layer,fb,path)
        setattr(Backend,method,call)
    runner_forward=ModelRunner.forward
    def observe(runner,fb,*a,**kwargs):
        result=runner_forward(runner,fb,*a,**kwargs)
        if audit and runner.is_draft_worker and result.logits_output.next_token_logits is not None:
            x=result.logits_output.next_token_logits
            last=x[-1]
            key=slot[0]
            if key not in logits: logits[key]=torch.empty_like(last)
            logits[key].copy_(last)
        return result
    ModelRunner.forward=observe
    prefill=Worker._draft_extend_for_prefill
    def begin(self,*args,**kwargs):
        selector.start()
        result=prefill(self,*args,**kwargs)
        selector.inspect(("prefill",))
        return result
    Worker._draft_extend_for_prefill=begin
    extend=Worker._draft_extend_for_decode
    def extended(self,*args,**kwargs):
        result=extend(self,*args,**kwargs)
        selector.inspect(("extend",))
        return result
    Worker._draft_extend_for_decode=extended
    worker_draft=Worker.draft
    def outer(self,batch):
        selector.worker_refresh(self,batch)
        out=worker_draft(self,batch)
        selector.inspect(("decode1","decode2"))
        if audit and selector.label=="long" and getattr(selector,"audit_history",0)>BUDGET and "accepted_sample" not in stored:
            stored["proposal"]=out.draft_token.detach().clone()
        if "meta" not in stored and (folder/"warmed").exists():
            save_json(folder/"draft-cache.json",meta)
            stored["meta"]=True
        if audit and "short" not in stored and (folder/"record").is_file():
            np.savez_compressed(folder/"draft-short-logits.npz",**{k:v.detach().float().cpu().numpy() for k,v in logits.items() if k!="extend"})
            stored["short"]=True
        return out
    Worker.draft=outer

    if audit:
        import sgl_kernel
        from sglang.srt.speculative import eagle_utils
        coins=eagle_utils._verify_coins
        def record_coins(*a,**kw):
            if selector.label=="long" and getattr(selector,"audit_history",0)>BUDGET and "accepted_sample" not in stored:
                sampling=kw["sampling_info"]
                assert not sampling.is_all_greedy and sampling.sampling_seed is not None
                stored["seed"]=int(sampling.sampling_seed.reshape(-1)[0].item())
            return coins(*a,**kw)
        eagle_utils._verify_coins=record_coins
        verify=sgl_kernel.tree_speculative_sampling_target_only
        def strict(*a,**kw):
            if selector.label=="long" and getattr(selector,"audit_history",0)>BUDGET and "accepted_sample" not in stored:
                actual=kw["candidates"].reshape(-1)
                assert torch.equal(stored["proposal"].reshape(-1),actual)
                assert kw["deterministic"] and kw["threshold_single"]==kw["threshold_acc"]==1.0
                assert kw["draft_probs"].count_nonzero().item()==0
                save_json(folder/"strict-sampling.json",dict(native_kernel=verify.__name__,
                     proposal="native deterministic top-1 of current draft",current_proposal_ids=actual.tolist(),
                     original_weights=True,actual_seed=stored["seed"],strict_threshold_single=kw["threshold_single"],
                     strict_threshold_accum=kw["threshold_acc"],target_probability_dtype=str(kw["target_probs"].dtype),
                     target_only_sampling=True,greedy=False))
                stored["accepted_sample"]=True
            return verify(*a,**kw)
        sgl_kernel.tree_speculative_sampling_target_only=strict
