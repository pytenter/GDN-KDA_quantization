"""Align the four target verify rows with the admitted ordinary decode attention reduction."""
from copy import copy

def install():
    import torch
    from sglang.srt.layers.attention.triton_backend import TritonAttnBackend as Backend
    original=Backend._forward_extend_unified
    def unified(self,q,o,layer,fb,*args,**kwargs):
        if self.is_draft_runner or not fb.forward_mode.is_target_verify():
            return original(self,q,o,layer,fb,*args,**kwargs)
        assert fb.batch_size==1 and q.shape[0]==4 and self.page_size==1
        assert self.enable_deterministic and layer.sliding_window_size in (None,-1)
        m=self.forward_metadata
        append=fb.out_cache_loc if m.out_cache_loc_full_physical is None else m.out_cache_loc_full_physical
        lens=m.kv_indptr[1:2]
        width=torch.full((1,),4,dtype=torch.int32,device=q.device)
        _,indices,_=self.build_unified_kv_indices(m.kv_indptr,m.kv_indices,torch.zeros_like(width),width,append,1)
        rb=copy(fb)
        rb._attn_output=None
        reduced=copy(m)
        reduced.attn_logits=self.cuda_graph_attn_logits[:1]
        reduced.attn_lse=self.cuda_graph_attn_lse[:1]
        reduced.lean_Mp=self.cuda_graph_lean_Mp
        reduced.lean_Lp=self.cuda_graph_lean_Lp
        reduced.lean_Op=self.cuda_graph_lean_Op
        reduced.lean_locks=self.cuda_graph_lean_locks
        reduced.kv_indices=indices
        self.forward_metadata=reduced
        try:
            for j in range(4):
                n=lens+j+1
                reduced.kv_indptr=torch.cat((torch.zeros_like(n),n))
                reduced.num_kv_splits=torch.empty_like(n)
                self.get_num_kv_splits(reduced.num_kv_splits,n)
                out=self.forward_decode(q[j:j+1],None,None,layer,rb,save_kv_cache=False)
                o[j:j+1].copy_(out.view_as(o[j:j+1]))
        finally:
            self.forward_metadata=m
        return o
    Backend._forward_extend_unified=unified
