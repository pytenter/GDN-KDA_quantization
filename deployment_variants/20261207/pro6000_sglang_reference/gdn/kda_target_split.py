"""Full-history KDA target verification using the admitted split-KV MLA decode.

Each of the four causal positions is one batched native decode call. Only the
integer index table is compacted. The original pre-verification history and
the four tentative KV writes remain in the model's own cache.
"""
from copy import copy
import os
from pathlib import Path

import torch
import triton
import triton.language as tl


@triton.jit
def _append_prefix(OLD_PTR, OLD, EXTEND, NEW_PTR, NEW,
                   POS: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0)
    x = tl.program_id(1) * TILE + tl.arange(0, TILE)
    start = tl.load(OLD_PTR + row)
    prefix = tl.load(OLD_PTR + row + 1) - start
    offset = tl.load(NEW_PTR + row)
    history = tl.load(OLD + start + x, x < prefix, 0)
    suffix = tl.load(EXTEND + row * 4 + x - prefix, (x >= prefix) & (x < prefix + POS + 1), 0)
    tl.store(NEW + offset + x, tl.where(x < prefix, history, suffix), x < prefix + POS + 1)


def install():
    from sglang.srt.layers.attention.triton_backend import TritonAttnBackend
    original = TritonAttnBackend._forward_extend_unified
    seen = set()

    def split(backend,q,out,layer,fb,*args,**kwargs):
        if backend.is_draft_runner or not fb.forward_mode.is_target_verify():
            return original(backend,q,out,layer,fb,*args,**kwargs)
        assert backend.use_mla and backend.page_size==1 and backend.enable_deterministic
        assert layer.sliding_window_size in (None,-1)
        depth = 4
        rows = fb.batch_size
        assert q.shape[0]==rows*depth
        metadata = backend.forward_metadata
        assert fb.spec_info.draft_token_num==depth
        append = metadata.out_cache_loc_full_physical
        if append is None:
            append = fb.out_cache_loc
        assert append.numel()==rows*depth
        ptr = metadata.kv_indptr[:rows+1]
        prefix = ptr[1:] - ptr[:-1]
        capacity = backend.req_to_token.shape[1] + depth
        assert capacity > 4096
        kv = metadata.kv_indices.new_empty(rows*capacity)
        decode_batch = copy(fb)
        decode_batch._attn_output = None
        reduced = copy(metadata)
        reduced.attn_logits = backend.cuda_graph_attn_logits[:rows]
        reduced.attn_lse = backend.cuda_graph_attn_lse[:rows]
        reduced.lean_Mp = backend.cuda_graph_lean_Mp
        reduced.lean_Lp = backend.cuda_graph_lean_Lp
        reduced.lean_Op = backend.cuda_graph_lean_Op
        reduced.lean_locks = backend.cuda_graph_lean_locks
        reduced.kv_indices = kv
        reduced.num_kv_splits = torch.empty_like(prefix)
        qs = q.reshape(rows,depth,-1)
        target = out.reshape(rows,depth,-1)
        backend.forward_metadata = reduced
        try:
            for position in range(depth):
                lengths = prefix + position + 1
                new_ptr = torch.cat((ptr[:1],lengths.cumsum(0,dtype=ptr.dtype)))
                _append_prefix[(rows,triton.cdiv(capacity,256))](ptr,metadata.kv_indices,append,new_ptr,kv,
                                                                position,256,num_warps=4)
                reduced.kv_indptr = new_ptr
                backend.get_num_kv_splits(reduced.num_kv_splits,lengths)
                decoded = backend.forward_decode(qs[:,position].contiguous(),None,None,layer,decode_batch,
                                                 save_kv_cache=False)
                target[:,position].copy_(decoded.reshape_as(target[:,position]))
        finally:
            backend.forward_metadata = metadata
        seen.add(int(layer.layer_id))
        if len(seen)==6:
            path = Path(os.environ["GDN_EVIDENCE"]) / "kda-target-split.txt"
            if not path.exists():
                path.write_text(f"MLA layers {sorted(seen)}, verify depth 4, batched full-prefix split KV\n")
        return out
    TritonAttnBackend._forward_extend_unified = split
