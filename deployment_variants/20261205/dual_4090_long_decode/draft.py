"""Hooks for the single draft MLA. All target attention backends retain their original code."""
import os
from copy import copy
from pathlib import Path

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
    import triton
    import working_kv
    from direct_kv import attend, extend_native
    from sparse import Selection, _observe_queries
    working_kv.attend=attend
    selector=Selection(arm,audit,os.environ["RIFT_ACTION"]=="profile",folder)
    stored={}
    meta={}
    draft_backends={}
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
        draft_backends[path]=backend
        if path in meta:return
        kb=backend.token_to_kv_pool.get_key_buffer(layer.layer_id)
        vb=backend.token_to_kv_pool.get_value_buffer(layer.layer_id)
        meta[path]=dict(layer=layer.layer_id,key_shape=list(kb.shape),value_shape=list(vb.shape),
                        key_dtype=str(kb.dtype),value_dtype=str(vb.dtype),q_dtype=str(q.dtype),
                        q_head_dim=layer.qk_head_dim,query_heads=layer.tp_q_head_num,
                        key_ptr=kb.data_ptr(),value_ptr=vb.data_ptr(),page_size=backend.page_size,
                        original_kv_pool=type(backend.token_to_kv_pool).__name__,
                        writes="out_cache_loc",scaling=float(layer.scaling),deterministic=backend.enable_deterministic)
    for method in ("forward_decode","forward_extend"):
        original_op=getattr(Backend,method)
        def call(self,*args,_fn=original_op,_name=method,**kwargs):
            if not self.is_draft_runner: return _fn(self,*args,**kwargs)
            q,k,v,layer,fb=args[:5]
            assert not self.enable_deterministic
            if _name=="forward_decode":
                path="decode"+str(getattr(self,"_rift_suffix",0))
            else:
                path="extend" if fb.forward_mode.is_draft_extend_v2() else "prefill"
            describe(self,q,layer,fb,path)
            if arm=="B":
                return _fn(self,*args,**kwargs)
            if _name=="forward_decode":
                return selector.dispatch(_fn,self,args,kwargs,q,layer,fb,path)
            selector.setup(q,layer)
            key=self.token_to_kv_pool.get_key_buffer(layer.layer_id)
            assert q.dtype==key.dtype==torch.bfloat16 and self.page_size==1 and fb.batch_size==1
            selector.cache=key
            if selector.by_head is None:
                selector.by_head=selector.old.expand(key.shape[1],-1).clone()
            if path=="prefill":
                n=q.shape[0]
                assert n<=4096
                selector.initial=n
                # The first refresh is over 64 decode queries after the small
                # AIME prompt. Ling prefill has unabsorbed 192-wide Q and
                # cannot seed the 576-wide MLA decode query ring.
                return _fn(self,*args,**kwargs)
            m=self.forward_metadata
            assert m.custom_mask is None
            inputs=q.reshape(q.shape[0],-1)
            assert inputs.shape[1]==selector.ring.shape[1]*selector.ring.shape[2]
            _observe_queries[(inputs.shape[0],triton.cdiv(inputs.shape[1],256))](
                inputs,selector.ring,selector.tags,m.kv_indptr,fb.spec_info.num_accept_tokens,inputs.shape[1],256)
            clone=copy(m)
            clone.kv_indptr,clone.kv_indices=selector.select(self,path,m.kv_indptr,m.kv_indices,0)
            if key.shape[1]>1:
                return extend_native(selector,_fn,self,args,kwargs,layer,m.kv_indptr,m.kv_indices,clone)
            self.forward_metadata=clone
            try:
                return _fn(self,*args,**kwargs)
            finally:
                self.forward_metadata=m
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
        return prefill(self,*args,**kwargs)
    Worker._draft_extend_for_prefill=begin
    extend=Worker._draft_extend_for_decode
    def extended(self,*args,**kwargs):
        return extend(self,*args,**kwargs)
    Worker._draft_extend_for_decode=extended
    worker_draft=Worker.draft
    def check_reads():
        if not audit or arm!="D" or not (folder/"warmed").is_file():
            return
        for path in ("decode1","decode2","extend"):
            if path not in selector.passed:
                continue
            ptr,full,short,chosen,logical,suffix=selector.passed[path]
            history=int(ptr[1].item())-suffix
            bucket="short" if history<=4096 else "long"
            receipt=folder/("read-"+path+"-"+bucket+".json")
            if receipt.exists() or history<8:
                continue
            kept=min(history,4096)
            assert int(short[1].item())==kept+suffix
            full=full.as_strided((history+suffix,),(1,),full.storage_offset())
            kv_heads=selector.cache.shape[1]
            if kv_heads>1:
                backend=draft_backends[path]
                if path=="extend":
                    physical,actual_ptr=backend._direct_native_extend
                    assert int(actual_ptr[1].item())==kept
                else:
                    physical,_=backend._direct_gqa_indices[path]
            else:
                physical=chosen.reshape(1,-1)
            recent=torch.arange(history-2048,history+suffix,device=full.device).expand(kv_heads,-1)
            positions=(torch.arange(history+suffix,device=full.device).expand(kv_heads,-1) if history<=4096
                       else torch.cat((selector.by_head.long(),recent),dim=1))
            assert torch.equal(full[positions],physical[:,:kept+suffix])
            save_json(receipt,dict(full_history=history,read_history=kept,private_suffix=suffix,
                      kv_heads=kv_heads,physical_slots_verified=True,keep_full_cache=True,
                      draft_cuda_graph_bound=path in draft_backends))

    def outer(self,batch):
        selector.worker_refresh(self,batch)
        out=worker_draft(self,batch)
        check_reads()
        if audit and selector.label=="long" and getattr(selector,"audit_history",0)>4096 and "accepted_sample" not in stored:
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
            if selector.label=="long" and getattr(selector,"audit_history",0)>4096 and "accepted_sample" not in stored:
                sampling=kw["sampling_info"]
                assert not sampling.is_all_greedy and sampling.sampling_seed is not None
                stored["seed"]=int(sampling.sampling_seed.reshape(-1)[0].item())
            return coins(*a,**kw)
        eagle_utils._verify_coins=record_coins
        verify=sgl_kernel.tree_speculative_sampling_target_only
        def strict(*a,**kw):
            if selector.label=="long" and getattr(selector,"audit_history",0)>4096 and "accepted_sample" not in stored:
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
