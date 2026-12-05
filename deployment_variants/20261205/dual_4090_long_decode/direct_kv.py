"""Experimental batch-one GQA. Each KV head reads selected slots in its original BF16 pool."""
import torch
import triton
import triton.language as tl

from prepare_kernels import HEAD_STRIDE


@triton.jit
def _indices(Full, Ptr, Old, Tail, Start, Length, Slots, Unified,
             SUFFIX: tl.constexpr, APPEND: tl.constexpr, STRIDE: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    h = tl.program_id(1)
    history = tl.maximum(tl.load(Ptr + 1) - SUFFIX, 0)
    kept = tl.minimum(history, 4096)
    old = tl.load(Old + h * 2048 + i, i < 2048, other=0)
    selected = tl.where(i < 2048, old, history - 4096 + i)
    logical = tl.where(history <= 4096, i, selected)
    logical = tl.where(i >= kept, history + i - kept, logical)
    prefix = kept + SUFFIX
    loc = tl.load(Full + logical, i < prefix, other=0)
    total = prefix
    if APPEND:
        total += tl.load(Length)
        suffix_loc = tl.load(Tail + tl.load(Start) + i - prefix, (i >= prefix) & (i < total), other=0)
        loc = tl.where(i >= prefix, suffix_loc, loc)
    tl.store(Slots + h * STRIDE + i, loc, i < total)
    if h == 0 and tl.program_id(0) == 0:
        tl.store(Unified, 0)
        tl.store(Unified + 1, total)


def attend(sel, fn, backend, args, kwargs, q, layer, fb, path, ptr, full, suffix, clone):
    from gdn_indexed_decode import decode_attention_fwd
    from gdn_indexed_extend import extend_attention_fwd_unified

    pool = backend.token_to_kv_pool
    keys = pool.get_key_buffer(layer.layer_id)
    values = pool.get_value_buffer(layer.layer_id)
    assert keys.shape[1:] == values.shape[1:] == (4, 256)
    assert q.dtype == keys.dtype == values.dtype == torch.bfloat16
    assert fb.batch_size == 1 and layer.tp_q_head_num == 16 and backend.page_size == 1
    assert not backend.use_mla and layer.sliding_window_size in (None, -1)
    assert layer.k_scale is None and layer.v_scale is None
    assert sel.by_head.shape == (4, 2048) and sel.by_head.is_contiguous()
    if not hasattr(backend, "_direct_gqa_indices"):
        backend._direct_gqa_indices = {}
    buffers = backend._direct_gqa_indices
    if path not in buffers:
        buffers[path] = (torch.empty((4, HEAD_STRIDE), device=q.device, dtype=torch.int32), ptr.new_empty(2))
    slots, unified = buffers[path]
    grid = (triton.cdiv(HEAD_STRIDE, 128), 4)
    previous = backend.forward_metadata
    backend.forward_metadata = clone
    try:
        if suffix:
            assert suffix in (1, 2)
            _indices[grid](full, ptr, sel.by_head, full, ptr, ptr, slots, unified, suffix, False, HEAD_STRIDE, 128)
            clone.kv_indices = slots
            original = backend.decode_attention_fwd
            backend.decode_attention_fwd = decode_attention_fwd
            try:
                # Native forward_decode writes K/V to the original physical cache.
                return fn(backend, *args, **kwargs)
            finally:
                backend.decode_attention_fwd = original

        assert path in ("prefill", "extend") and 1 <= q.shape[0] <= 4
        builder = backend.build_unified_kv_indices
        original = backend.extend_attention_fwd_unified

        def build(prefix_ptr, unused, start, length, native_tail, batch):
            assert batch == 1 and native_tail.ndim == 1
            _indices[grid](full, ptr, sel.by_head, native_tail, start, length, slots, unified,
                           0, True, HEAD_STRIDE, 128)
            return unified, slots, prefix_ptr[1:2]

        backend.build_unified_kv_indices = build
        backend.extend_attention_fwd_unified = extend_attention_fwd_unified
        try:
            # Preserve native causal masks, private candidate length, and absolute RoPE.
            return fn(backend, *args, **kwargs)
        finally:
            backend.build_unified_kv_indices = builder
            backend.extend_attention_fwd_unified = original
    finally:
        backend.forward_metadata = previous


def extend_native(sel, fn, backend, args, kwargs, layer, ptr, full, clone):
    """Use a per-head table for the native two-stage kernel's shared prefix."""
    from gdn_indexed_extend import extend_attention_fwd

    cache = backend.token_to_kv_pool.get_key_buffer(layer.layer_id)
    assert cache.shape[1:] == (4, 256) and sel.by_head.shape == (4, 2048)
    assert layer.sliding_window_size in (None, -1) and clone.custom_mask is None
    if not hasattr(backend, "_direct_native_extend"):
        backend._direct_native_extend = (
            torch.empty((4, HEAD_STRIDE), device=ptr.device, dtype=torch.int32), ptr.new_empty(2))
    slots, short_ptr = backend._direct_native_extend
    _indices[(triton.cdiv(HEAD_STRIDE, 128), 4)](
        full, ptr, sel.by_head, full, ptr, ptr, slots, short_ptr,
        0, False, HEAD_STRIDE, 128)
    clone.kv_indices, clone.kv_indptr = slots, short_ptr
    original = backend.extend_attention_fwd
    previous = backend.forward_metadata
    backend.extend_attention_fwd = extend_attention_fwd
    backend.forward_metadata = clone
    try:
        return fn(backend, *args, **kwargs)
    finally:
        backend.extend_attention_fwd = original
        backend.forward_metadata = previous
