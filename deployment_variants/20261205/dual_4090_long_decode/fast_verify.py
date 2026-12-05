"""Route a four-position NEXTN verifier through ordinary split-KV decode.

The outer Triton extend writes target KV with the native implementation.
Replace only its attention call, preserving the four original causal lengths
and the same backing pool. The global deterministic flag remains disabled.
"""
from copy import copy
import os

import torch


def install():
    from sglang.srt.layers.attention.triton_backend import TritonAttnBackend as Backend

    assert not getattr(install, "active", False)
    install.active = True
    install.layers = set()
    install.errors = {}
    ordinary_extend = Backend.forward_extend
    audit = os.environ.get("DUAL_GATE") == "1"

    def forward_extend(backend, q, k, v, layer, batch, *args, **kwargs):
        if backend.is_draft_runner or not batch.forward_mode.is_target_verify():
            return ordinary_extend(backend, q, k, v, layer, batch, *args, **kwargs)
        assert not backend.enable_deterministic and backend.topk == 1
        assert batch.batch_size == 1 and q.shape[0] == 4 and backend.page_size == 1
        assert layer.sliding_window_size in (None, -1)
        original = backend.extend_attention_fwd

        def causal_split(q, k, v, out, key_pool, value_pool, qo_ptr, kv_ptr, kv_slots,
                         custom_mask, causal, *tail, **opts):
            assert causal and opts.get("sinks") is None and opts.get("score_mod") is None
            assert int(opts.get("sliding_window_size", -1)) == -1
            assert backend.token_to_kv_pool.get_key_buffer(layer.layer_id).data_ptr() == key_pool.data_ptr()
            assert backend.token_to_kv_pool.get_value_buffer(layer.layer_id).data_ptr() == value_pool.data_ptr()
            metadata = backend.forward_metadata
            target = (batch.out_cache_loc if metadata.out_cache_loc_full_physical is None
                      else metadata.out_cache_loc_full_physical)
            context = kv_ptr[1:2]
            zero = torch.zeros_like(context)
            width = torch.full_like(context, 4)
            _, indices, _ = backend.build_unified_kv_indices(kv_ptr, kv_slots, zero, width, target, 1)

            reduced = copy(metadata)
            reduced.attn_logits = backend.cuda_graph_attn_logits[:1]
            reduced.attn_lse = backend.cuda_graph_attn_lse[:1]
            reduced.lean_Mp = backend.cuda_graph_lean_Mp
            reduced.lean_Lp = backend.cuda_graph_lean_Lp
            reduced.lean_Op = backend.cuda_graph_lean_Op
            reduced.lean_locks = backend.cuda_graph_lean_locks
            reduced.kv_indices = indices
            one = copy(batch)
            one._attn_output = None
            reference = None
            if audit:
                reference = torch.empty_like(out)
                original(q, k, v, reference, key_pool, value_pool, qo_ptr, kv_ptr, kv_slots,
                         custom_mask, causal, *tail, **opts)

            backend.forward_metadata = reduced
            try:
                for position in range(4):
                    length = context + position + 1
                    reduced.kv_indptr = torch.cat((zero, length))
                    reduced.num_kv_splits = torch.empty_like(length)
                    backend.get_num_kv_splits(reduced.num_kv_splits, length)
                    row = backend.forward_decode(q[position:position+1], None, None, layer, one,
                                                 save_kv_cache=False)
                    out[position:position+1].copy_(row.view_as(out[position:position+1]))
            finally:
                backend.forward_metadata = metadata
            idx = int(layer.layer_id)
            install.layers.add(idx)
            if audit:
                expected = reference.float().flatten(1)
                actual = out.float().flatten(1)
                error = (actual-expected).norm(dim=1) / expected.norm(dim=1).clamp_min(1.e-8)
                if idx not in install.errors:
                    install.errors[idx] = torch.zeros_like(error)
                install.errors[idx].copy_(error)

        backend.extend_attention_fwd = causal_split
        try:
            return ordinary_extend(backend, q, k, v, layer, batch, *args, **kwargs)
        finally:
            backend.extend_attention_fwd = original

    Backend.forward_extend = forward_extend
