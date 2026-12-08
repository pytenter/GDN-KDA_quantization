"""Keep vLLM's candidate-slot protocol while applying the author's LQ step/flush.

The copy and scatter kernels only move packed checkpoints, window records and
outputs. All state arithmetic is in LeapQuant's unmodified TileLang kernels.
"""

import os
import sys

import torch
import triton
import triton.language as tl

_TRACE = None
_INSTALLED = False
_SHARED_VERIFY = os.environ.get("PRO6000_GDN_SHARED_VERIFY") == "1"


def set_shared_verify(enabled):
    global _SHARED_VERIFY
    _SHARED_VERIFY = bool(enabled)


def materialize_shared_slot(state, ssm, indices, source):
    from gdn_shared_verify import materialize_shared_slot as restore

    restore(state, ssm, indices, source)


def trace_shared_route(route, columns, *, implementation="shared"):
    if _TRACE is None:
        return
    capture = torch.cuda.is_current_stream_capturing()
    entry = dict(phase="shared_checkpoint", execution="cuda_graph_capture" if capture else "eager",
                 rows=route.shape[1], width=columns, implementation=implementation)
    if not capture:
        active = route[0] > 0
        shared = route[3] > 0
        entry.update(shared_rows=int(shared.sum()), legacy_rows=int((active & ~shared).sum()))
    _TRACE.append(entry)


def enable_trace():
    """Enable path evidence in a separate qualification process."""
    global _TRACE
    _TRACE = []


def drain_trace():
    global _TRACE
    events = _TRACE or []
    _TRACE = None
    return events


@triton.jit
def _copy_vector(ptr, src, dst, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    for chunk in range(tl.cdiv(WIDTH, BLOCK)):
        index = chunk * BLOCK + tl.arange(0, BLOCK)
        data = tl.load(ptr + src + index, index < WIDTH, other=0)
        tl.store(ptr + dst + index, data, index < WIDTH)


@triton.jit
def _copy_state(
    Packed, Keys, Updates, Weights, Decays, Gates, Counters, Src, Dst,
    HV: tl.constexpr, STATE_STRIDE: tl.constexpr, HEAD_STRIDE: tl.constexpr,
    PACKED: tl.constexpr, L: tl.constexpr, K: tl.constexpr, V: tl.constexpr,
    KA: tl.constexpr, BLOCK: tl.constexpr,
):
    row, head = tl.program_id(0), tl.program_id(1)
    source = tl.load(Src + row).to(tl.int64)
    target = tl.load(Dst + row).to(tl.int64)
    if source > 0 and target > 0 and source != target:
        src_head = source * HV + head
        dst_head = target * HV + head
        _copy_vector(
            Packed, source * STATE_STRIDE + head * HEAD_STRIDE,
            target * STATE_STRIDE + head * HEAD_STRIDE, PACKED, BLOCK,
        )
        _copy_vector(Keys, src_head * L * K, dst_head * L * K, L * K, BLOCK)
        _copy_vector(Updates, src_head * L * V, dst_head * L * V, L * V, BLOCK)
        _copy_vector(Weights, src_head * L, dst_head * L, L, BLOCK)
        _copy_vector(Decays, src_head * KA, dst_head * KA, KA, BLOCK)
        _copy_vector(Gates, src_head * L * KA, dst_head * L * KA, L * KA, BLOCK)
        tl.store(Counters + dst_head, tl.load(Counters + src_head))


def copy_packed_slots(state, ssm, source, target):
    """Copy exact integer checkpoint bits and corresponding author window state."""
    heads, k, v, window, rank = state.HV, state.K, state.V, state.L, state.R
    ka = k if state.kda else 1
    assert source.shape == target.shape and source.ndim == 1
    assert ssm.dtype == torch.float32 and ssm.stride()[1:] == (v * k, k, 1)
    assert (window, rank) == (16, 4)
    assert all(x.is_contiguous() for x in (
        source, target, state.Kbuf, state.Ubuf, state.Wbuf, state.Pbuf,
        state.Gbuf, state.hcnt,
    ))
    # One head's checkpoint is a byte-addressed prefix of the backing FP32
    # head. Reinterpret as int32 to preserve NaN bit patterns in stored codes.
    packed_words = v * k // 4 + k + v + rank * (k + v) // 2
    _copy_state[(source.numel(), heads)](
        ssm.view(torch.int32), state.Kbuf, state.Ubuf, state.Wbuf, state.Pbuf,
        state.Gbuf, state.hcnt, source, target, heads, ssm.stride(0), v * k,
        packed_words, window, k, v, ka, 256, num_warps=4,
    )


@triton.jit
def _scatter_active_output(Values, Out, Position, Destination, WIDTH: tl.constexpr,
                           BLOCK: tl.constexpr):
    row = tl.program_id(0)
    tile = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    index = tl.load(Position + row).to(tl.int64)
    valid = tl.load(Destination + row) > 0
    projected = tl.load(Values + row * WIDTH + tile, tile < WIDTH, other=0)
    tl.store(Out + index * WIDTH + tile, projected, valid & (tile < WIDTH))


def packed_slot_indices(slots):
    """Materialize TileLang's exact int32 stride-one row ABI when necessary."""
    assert slots.ndim == 1
    if slots.dtype == torch.int32 and slots.stride(0) == 1:
        return slots
    # A length-one view can be contiguous by PyTorch's definition even when
    # its stride is greater than one. The kernel checks the literal stride.
    packed = torch.empty(slots.shape, dtype=torch.int32, device=slots.device)
    return packed.copy_(slots)


def decode_author(state, ssm, mixed, a, b, a_log, dt_bias, slots, out, phase,
                   candidate=None):
    slots = packed_slot_indices(slots)
    capture = torch.cuda.is_current_stream_capturing() if _TRACE is not None else False
    before = None
    if _TRACE is not None and not capture:
        active = slots > 0
        before = state.hcnt.index_select(0, slots.clamp_min(0).long())
        expected = torch.where(before == state.L - 1, 0, before + 1)
    state.decode(ssm, mixed, a, b, a_log, dt_bias, slots, out)
    if _TRACE is not None:
        event = dict(
            model="kda" if state.kda else "gdn", phase=phase,
            execution="cuda_graph_capture" if capture else "eager",
            step="make_kda_step" if state.kda else "make_gdn_step",
            flush="make_flush", candidate=candidate, invocation_rows=slots.numel(),
        )
        if before is not None:
            after = state.hcnt.index_select(0, slots.clamp_min(0).long())
            hits = (before == state.L - 1) & active[:, None]
            resets = (after == 0) & hits
            event.update(
                active_rows=int(active.sum()), boundary_heads=int(hits.sum()),
                reset_boundary_heads=int(resets.sum()),
            )
            if not bool(((after == expected) | ~active[:, None]).all()):
                raise RuntimeError("Author step/flush did not advance the W16 counter")
        _TRACE.append(event)
    return out


def verify_chain(state, ssm, mixed, a, b, a_log, dt_bias, indices, cu_seqlens,
                 previous_accepted):
    """Apply the author kernels in candidate order and leave a state per prefix.

    Native vLLM starts a new verify round at indices[row, previous_accepted-1].
    It subsequently selects the state for this round by passing the next
    accepted-prefix length. Padding never writes to vLLM's null state slot 0.
    """
    assert indices.ndim == 2 and 0 < indices.shape[1] <= 4
    assert cu_seqlens.ndim == previous_accepted.ndim == 1
    rows = cu_seqlens.numel() - 1
    tokens = mixed.shape[0]
    assert rows > 0 and tokens > 0 and rows <= indices.shape[0]
    assert previous_accepted.numel() >= rows and a.shape[0] == b.shape[0] == tokens
    if mixed.dtype != torch.bfloat16:
        raise RuntimeError("Author verification requires BF16 projected Q/K/V")
    indices = indices[:rows]
    if _SHARED_VERIFY and not state.kda:
        from gdn_shared_verify import verify_shared

        return verify_shared(state, ssm, mixed, a, b, a_log, dt_bias, indices,
                             cu_seqlens, previous_accepted[:rows])
    columns = indices.shape[1]
    accepted = previous_accepted[:rows].long()
    source = indices.gather(1, (accepted - 1).clamp(0, columns - 1)[:, None])
    source = source.flatten().to(torch.int32).contiguous()
    starts, stops = cu_seqlens[:-1], cu_seqlens[1:]
    output = mixed.new_zeros((tokens, state.HV, state.V))
    candidate_output = mixed.new_empty((rows, state.HV, state.V))
    width = state.HV * state.V
    for candidate in range(columns):
        position = (starts + candidate).contiguous()
        active = (position < stops) & (source > 0)
        target = torch.where(active, indices[:, candidate], 0).to(torch.int32)
        copy_packed_slots(state, ssm, source, target)
        take = position.clamp(0, tokens - 1).long()
        decode_author(
            state, ssm, mixed.index_select(0, take), a.index_select(0, take),
            b.index_select(0, take), a_log, dt_bias, target, candidate_output,
            "verify", candidate,
        )
        _scatter_active_output[(rows, triton.cdiv(width, 256))](
            candidate_output, output, position, target, width, 256,
        )
        source = target
    return output


def install(batch, *, trace=False):
    """Install author ordinary GDN and explicit compressed GDN verification."""
    global _INSTALLED
    if _INSTALLED:
        raise RuntimeError("GDN LeapQuant adapter already installed")
    if "vllm" not in sys.modules:
        os.environ.setdefault("VLLM_GDN_DECODE_KERNEL", "triton")
    from leapquant.state import LeapQuantState, get_state
    from leapquant.vllm import gdn as author
    from vllm.forward_context import get_forward_context
    from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as gdn

    cls = gdn.QwenGatedDeltaNetAttention
    native_core = cls._forward_core
    author.install([batch])
    author_core = cls._forward_core
    author_gating = gdn.fused_sigmoid_gating_delta_rule_update
    active = None
    if trace:
        enable_trace()
    original_decode = LeapQuantState.decode
    original_dequantize = LeapQuantState.dequantize
    original_quantize = LeapQuantState.quantize

    if _SHARED_VERIFY:
        from gdn_shared_verify import initialize_shared_slots

        original_init = LeapQuantState.__init__

        def shared_init(state, *args, **kwargs):
            original_init(state, *args, **kwargs)
            if not state.kda:
                initialize_shared_slots(state)

        LeapQuantState.__init__ = shared_init

    def traced_decode(state, ssm, mixed, a, b, a_log, dt_bias, slots, out):
        slots = packed_slot_indices(slots)
        if _TRACE is None or active is not None:
            return original_decode(state, ssm, mixed, a, b, a_log, dt_bias, slots, out)
        capture = torch.cuda.is_current_stream_capturing()
        event = dict(model="kda" if state.kda else "gdn", phase="ordinary",
                     execution="cuda_graph_capture" if capture else "eager",
                     step="make_kda_step" if state.kda else "make_gdn_step",
                     flush="make_flush", invocation_rows=slots.numel())
        if not capture:
            heads_before = state.hcnt.index_select(0, slots.clamp_min(0).long())
            boundary = (heads_before == state.L - 1) & (slots[:, None] > 0)
        result = original_decode(state, ssm, mixed, a, b, a_log, dt_bias, slots, out)
        if not capture:
            heads_after = state.hcnt.index_select(0, slots.clamp_min(0).long())
            event.update(active_rows=int((slots > 0).sum()),
                         boundary_heads=int(boundary.sum()),
                         reset_boundary_heads=int(((heads_after == 0) & boundary).sum()))
        _TRACE.append(event)
        return result

    def packed_dequantize(state, ssm, slots):
        return original_dequantize(state, ssm, packed_slot_indices(slots))

    def packed_quantize(state, ssm, slots):
        return original_quantize(state, ssm, packed_slot_indices(slots))

    LeapQuantState.decode = traced_decode
    LeapQuantState.dequantize = packed_dequantize
    LeapQuantState.quantize = packed_quantize

    def gating(**kwargs):
        previous_accepted = kwargs.get("num_accepted_tokens")
        if active is None or previous_accepted is None:
            return author_gating(**kwargs)
        layer, state = active
        q, k, v = (kwargs[name] for name in ("q", "k", "v"))
        assert q.ndim == k.ndim == v.ndim == 4 and q.shape[0] == 1
        assert kwargs["inplace_final_state"] and kwargs["use_qk_l2norm_in_kernel"]
        assert kwargs["initial_state"] is layer.kv_cache[1]
        tokens = q.shape[1]
        mixed = torch.cat([x.reshape(tokens, -1) for x in (q, k, v)], dim=1)
        output = verify_chain(
            state, layer.kv_cache[1], mixed, kwargs["a"], kwargs["b"],
            kwargs["A_log"], kwargs["dt_bias"], kwargs["ssm_state_indices"],
            kwargs["cu_seqlens"], previous_accepted,
        )
        return output.unsqueeze(0), None

    def forward_core(layer, mixed_qkv, b, a, core_attn_out):
        nonlocal active
        md_raw = get_forward_context().attn_metadata
        md = md_raw.get(layer.prefix) if isinstance(md_raw, dict) else None
        if layer.enable_fused_gdn_decode:
            raise RuntimeError("The original CUDA fused GDN path bypasses LeapQuant")
        if md is None or md.spec_sequence_masks is None:
            if _SHARED_VERIFY and md is not None and md.non_spec_state_indices_tensor is not None:
                ssm = layer.kv_cache[1]
                state = get_state(layer, ssm, H=layer.num_k_heads // layer.tp_size, nmax=batch)
                slots = md.non_spec_state_indices_tensor.reshape(-1).clamp_min(0)
                materialize_shared_slot(state, ssm, slots[:, None], slots)
            return author_core(layer, mixed_qkv, b, a, core_attn_out)
        if getattr(layer.cache_config, "mamba_cache_mode", "none") != "none":
            raise RuntimeError("Compressed verification requires non-align Mamba cache mode")
        if md.num_decodes:
            raise RuntimeError("Unexpected ordinary decode in speculative GDN metadata")
        if not md.num_spec_decodes or md.spec_state_indices_tensor is None:
            raise RuntimeError("Speculative metadata did not contain candidate state slots")
        ssm = layer.kv_cache[1]
        state = get_state(layer, ssm, H=layer.num_k_heads // layer.tp_size, nmax=batch)
        prefill = md.prefill_state_indices if md.num_prefills else None
        if prefill is not None:
            # Native prefill still uses dense state, as in the author plugin.
            # This tensor contains only the non-speculative prefill rows.
            prefill = prefill.reshape(-1).clamp_min(0)
            if _SHARED_VERIFY:
                materialize_shared_slot(state, ssm, prefill[:, None], prefill)
            state.dequantize(ssm, prefill)
            if _TRACE is not None:
                _TRACE.append(dict(model="gdn", phase="prefill",
                                   path="native_chunk_round_trip", rows=prefill.numel()))
        if active is not None:
            raise RuntimeError("Overlapping GDN verification contexts")
        active = (layer, state)
        try:
            result = native_core(layer, mixed_qkv, b, a, core_attn_out)
        finally:
            active = None
        if prefill is not None:
            state.quantize(ssm, prefill)
        return result

    gdn.fused_sigmoid_gating_delta_rule_update = gating
    cls._forward_core = forward_core
    _INSTALLED = True
