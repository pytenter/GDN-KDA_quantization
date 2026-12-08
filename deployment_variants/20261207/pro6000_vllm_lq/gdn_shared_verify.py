"""Retain one immutable packed checkpoint for an in-window GDN verify chain."""

import os

import torch
import triton
import triton.language as tl

_FUSED_VERIFY = os.environ.get("PRO6000_GDN_FUSED_VERIFY") == "1"


@triton.jit
def _plan(Indices, Offsets, Accepted, Shared, Packed, Count, Route, Picks, N: tl.constexpr,
          C: tl.constexpr, ROW_STRIDE: tl.constexpr, COL_STRIDE: tl.constexpr,
          ACCEPT_STRIDE: tl.constexpr, HV: tl.constexpr, STATE: tl.constexpr,
          HEAD: tl.constexpr, SNAP: tl.constexpr, L: tl.constexpr, TOKENS: tl.constexpr,
          HEAD_BLOCK: tl.constexpr, ROW_BLOCK: tl.constexpr):
    row = tl.program_id(0) * ROW_BLOCK + tl.arange(0, ROW_BLOCK)
    heads = tl.arange(0, HEAD_BLOCK)
    valid = row < N
    table = Indices + row * ROW_STRIDE
    anchor = tl.load(table, valid, 0)
    accept = tl.load(Accepted + row * ACCEPT_STRIDE, valid, 1)
    src = tl.load(table + tl.minimum(tl.maximum(accept - 1, 0), C - 1) * COL_STRIDE,
                  valid, 0)
    start = tl.load(Offsets + row, valid, 0)
    end = tl.load(Offsets + row + 1, valid, 0)
    live = valid & (anchor > 0) & (src > 0) & (end > start)
    prev = tl.load(Shared + anchor, live, 0) != 0
    dense_count = tl.load(Count + src[:, None] * HV + heads[None, :],
                          live[:, None] & ~prev[:, None] & (heads[None, :] < HV), 0)
    logged_count = tl.load(Packed + src[:, None].to(tl.int64) * STATE
                           + heads[None, :] * HEAD + SNAP + L + 1,
                           live[:, None] & prev[:, None] & (heads[None, :] < HV), 0)
    h = tl.max(tl.where(prev[:, None], logged_count, dense_count), axis=1)
    fast = live & (h + end - start < L)
    tl.store(Route + row, tl.where(live, anchor, 0), valid)
    tl.store(Route + N + row, tl.where(live, src, 0), valid)
    tl.store(Route + N * 2 + row, prev.to(tl.int32), valid)
    tl.store(Route + N * 3 + row, fast.to(tl.int32), valid)
    parent = tl.where(live, src, 0)
    for c in tl.static_range(C):
        position = start + c
        child = tl.load(table + c * COL_STRIDE, valid & (position < end) & (parent > 0), 0)
        present = child > 0
        branch = tl.where(fast, 0, child)
        decode_slot = tl.where(fast & present, anchor, branch)
        base = Route + N * (4 + 5 * c) + row
        tl.store(base, parent, valid)
        tl.store(base + N, branch, valid)
        tl.store(base + N * 2, decode_slot, valid)
        tl.store(base + N * 3, tl.where(fast, child, 0), valid)
        tl.store(base + N * 4, position, valid)
        tl.store(Picks + N * c + row, tl.minimum(tl.maximum(position, 0), TOKENS - 1), valid)
        parent = child


@triton.jit
def _copy_vector(ptr, src, dst, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    for chunk in range(tl.cdiv(WIDTH, BLOCK)):
        off = chunk * BLOCK + tl.arange(0, BLOCK)
        tl.store(ptr + dst + off, tl.load(ptr + src + off, off < WIDTH, 0), off < WIDTH)


@triton.jit
def _prepare(Packed, Keys, Updates, Weights, Decays, Count, Route, N: tl.constexpr,
             HV: tl.constexpr, STATE: tl.constexpr, HEAD: tl.constexpr,
             SNAP: tl.constexpr, WORDS: tl.constexpr, K: tl.constexpr, V: tl.constexpr,
             L: tl.constexpr, BLOCK: tl.constexpr):
    row, head = tl.program_id(0), tl.program_id(1)
    anchor = tl.load(Route + row).to(tl.int64)
    source = tl.load(Route + N + row).to(tl.int64)
    prev = tl.load(Route + 2 * N + row) != 0
    fast = tl.load(Route + 3 * N + row) != 0
    if source > 0 and (prev or fast):
        checkpoint = tl.where(prev, anchor, source)
        work = tl.where(fast, anchor, source)
        sh, wh = source * HV + head, work * HV + head
        if checkpoint != work:
            ch = checkpoint * HV + head
            _copy_vector(Packed, checkpoint * STATE + head * HEAD,
                         work * STATE + head * HEAD, WORDS, BLOCK)
            _copy_vector(Keys, ch * L * K, wh * L * K, L * K, BLOCK)
            _copy_vector(Updates, ch * L * V, wh * L * V, L * V, BLOCK)
        w = tl.arange(0, L)
        if prev:
            snap = Packed + source * STATE + head * HEAD + SNAP
            weight = tl.load(snap + w).to(tl.float32, bitcast=True)
            decay = tl.load(snap + L).to(tl.float32, bitcast=True)
            count = tl.load(snap + L + 1)
        else:
            weight = tl.load(Weights + sh * L + w)
            decay = tl.load(Decays + sh)
            count = tl.load(Count + sh)
        tl.store(Weights + wh * L + w, weight)
        tl.store(Decays + wh, decay)
        tl.store(Count + wh, count)


@triton.jit
def _mark(Shared, Route, N: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    anchor = tl.load(Route + row, row < N, 0)
    fast = tl.load(Route + 3 * N + row, row < N, 0)
    tl.store(Shared + anchor, fast, (row < N) & (anchor > 0))


@triton.jit
def _record_and_scatter(Values, Out, Packed, Weights, Decays, Count, Slot, SnapDst,
                        Position, HV: tl.constexpr, STATE: tl.constexpr, HEAD: tl.constexpr,
                        SNAP: tl.constexpr, L: tl.constexpr, V: tl.constexpr, BLOCK: tl.constexpr):
    row, group = tl.program_id(0), tl.program_id(1)
    slot = tl.load(Slot + row).to(tl.int64)
    if slot > 0:
        position = tl.load(Position + row)
        off = group * BLOCK + tl.arange(0, BLOCK)
        width: tl.constexpr = HV * V
        val = tl.load(Values + row * width + off, off < width, 0)
        tl.store(Out + position * width + off, val, off < width)
        dst = tl.load(SnapDst + row).to(tl.int64)
        if dst > 0:
            # Each output tile owns the snapshot for the same value heads.
            for j in tl.static_range(BLOCK // V):
                head = group * (BLOCK // V) + j
                if head < HV:
                    w = tl.arange(0, L)
                    sh = slot * HV + head
                    snap = Packed + dst * STATE + head * HEAD + SNAP
                    value = tl.load(Weights + sh * L + w).to(tl.int32, bitcast=True)
                    tl.store(snap + w, value)
                    tl.store(snap + L, tl.load(Decays + sh).to(tl.int32, bitcast=True))
                    tl.store(snap + L + 1, tl.load(Count + sh))


def _layout(state, ssm):
    assert not state.kda and (state.K, state.V, state.L, state.R) == (128, 128, 16, 4)
    assert ssm.dtype == torch.float32 and ssm.stride()[1:] == (state.K * state.V, state.K, 1)
    head = state.K * state.V
    words = head // 4 + state.K + state.V + state.R * (state.K + state.V) // 2
    # The author checkpoint uses only the start of each reserved FP32 slot.
    # The unused final words store per-candidate W, P and h without a new pool.
    snap = head - (state.L + 2)
    assert snap >= words
    return head, words, snap


def initialize_shared_slots(state):
    if not hasattr(state, "_gdn_shared_anchors"):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Shared checkpoint metadata must be initialized before graph capture")
        state._gdn_shared_anchors = torch.zeros(
            state.NS, dtype=torch.int32, device=state.hcnt.device)
    return state._gdn_shared_anchors


def _prepare_rows(state, ssm, route, rows, head, words, snap):
    _prepare[(rows, state.HV)](
        ssm.view(torch.int32), state.Kbuf, state.Ubuf, state.Wbuf, state.Pbuf,
        state.hcnt, route, rows, state.HV, ssm.stride(0), head, snap,
        words, state.K, state.V, state.L, 256, num_warps=4)
    _mark[(triton.cdiv(rows, 128),)](initialize_shared_slots(state), route, rows, 128)


def materialize_shared_slot(state, ssm, indices, source):
    """Restore the chosen prefix to its original slot and leave shared mode."""
    if not hasattr(state, "_gdn_shared_anchors") or not source.numel():
        return
    head, words, snap = _layout(state, ssm)
    anchor = indices[:source.numel(), 0]
    live = (anchor > 0) & (source > 0)
    anchor = torch.where(live, anchor, 0).to(torch.int32)
    prev = initialize_shared_slots(state).index_select(0, anchor)
    route = torch.stack((anchor, source.to(torch.int32), prev, torch.zeros_like(anchor)))
    _prepare_rows(state, ssm, route, source.numel(), head, words, snap)


def committed_lengths(state, ssm, indices, source):
    """Read the logical prefix lengths for qualification, without materializing."""
    if not hasattr(state, "_gdn_shared_anchors"):
        return state.hcnt[source]
    _, _, snap = _layout(state, ssm)
    is_shared = initialize_shared_slots(state)[indices[:, 0].long()] != 0
    saved = ssm.view(torch.int32).flatten(2)[source, :, snap + state.L + 1]
    return torch.where(is_shared[:, None], saved, state.hcnt[source])


def verify_shared(state, ssm, mixed, a, b, a_log, dt_bias, indices, offsets, accepted):
    from gdn_verify import _scatter_active_output, copy_packed_slots, decode_author, trace_shared_route

    head, words, snap = _layout(state, ssm)
    rows = offsets.numel() - 1
    columns = indices.shape[1]
    fused = _FUSED_VERIFY and columns == 4
    assert offsets.stride(0) == 1
    tokens = mixed.shape[0]
    route = torch.empty((4 + 5 * columns, rows), dtype=torch.int32, device=mixed.device)
    picks = torch.empty(columns * rows, dtype=torch.int32, device=mixed.device)
    packed = ssm.view(torch.int32)
    _plan[(triton.cdiv(rows, 8),)](
        indices, offsets, accepted, initialize_shared_slots(state), packed, state.hcnt, route, picks,
        rows, columns, *indices.stride(), accepted.stride(0), state.HV, ssm.stride(0),
        head, snap, state.L, tokens, triton.next_power_of_2(state.HV), 8, num_warps=4)
    trace_shared_route(route, columns, implementation="fused" if fused else "shared")
    _prepare_rows(state, ssm, route, rows, head, words, snap)
    gathered = [x.index_select(0, picks).unflatten(0, (columns, rows)) for x in (mixed, a, b)]
    out = mixed.new_zeros((tokens, state.HV, state.V))
    if fused:
        from gdn_fused_verify import run_fused

        run_fused(state, ssm, mixed, a, b, a_log, dt_bias, route, out)
    step_out = mixed.new_empty((rows, state.HV, state.V))
    for candidate in range(columns):
        parent, slow, slot, snapshot, position = route[4 + 5 * candidate:9 + 5 * candidate]
        if fused:
            slot = slow
        copy_packed_slots(state, ssm, parent, slow)
        decode_author(state, ssm, *(x[candidate] for x in gathered), a_log, dt_bias,
                      slot, step_out, "verify_shared", candidate)
        grid = (rows, triton.cdiv(state.HV * state.V, 256))
        if fused:
            _scatter_active_output[grid](step_out, out, position, slot, state.HV * state.V, 256)
        else:
            _record_and_scatter[grid](
                step_out, out, packed, state.Wbuf, state.Pbuf, state.hcnt, slot, snapshot,
                position, state.HV, ssm.stride(0), head, snap, state.L, state.V, 256,
                num_warps=4)
    return out
