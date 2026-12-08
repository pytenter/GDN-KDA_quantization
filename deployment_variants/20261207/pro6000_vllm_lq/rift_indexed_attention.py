"""BF16 token-indexed draft attention over the original vLLM KV cache.

The indexed read path is independent of the production cache update, which
must still use vLLM's original absolute slot mapping. Supports GQA and the
single-KV-head absorbed MLA representation used by Ling.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _partials(Q, K, V, Positions, Slots, QueryPositions, QueryRequests,
              Partial, Normalizer, Maxima, Scale,
              Q0: tl.constexpr, Q1: tl.constexpr, Q2: tl.constexpr,
              K0: tl.constexpr, K1: tl.constexpr, K2: tl.constexpr, K3: tl.constexpr,
              V0: tl.constexpr, V1: tl.constexpr, V2: tl.constexpr, V3: tl.constexpr,
              N_HEADS: tl.constexpr, KV_HEADS: tl.constexpr, PAGE_SIZE: tl.constexpr,
              D_K: tl.constexpr, D_V: tl.constexpr, WIDTH: tl.constexpr,
              SPLITS: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_V: tl.constexpr,
              BLOCK_T: tl.constexpr):
    qi = tl.program_id(0)
    qh = tl.program_id(1)
    split = tl.program_id(2)
    req = tl.load(QueryRequests + qi)
    pos = tl.load(QueryPositions + qi)
    kh = qh // (N_HEADS // KV_HEADS)

    ki = tl.arange(0, BLOCK_K)
    vi = tl.arange(0, BLOCK_V)
    q = tl.load(Q + qi * Q0 + qh * Q1 + ki * Q2, ki < D_K, 0).to(tl.float32)
    offsets = tl.arange(0, BLOCK_T)
    history = tl.maximum(req, 0) * KV_HEADS * WIDTH + kh * WIDTH
    stride = tl.cdiv(tl.cdiv(WIDTH, SPLITS), BLOCK_T) * BLOCK_T

    # A finite floor keeps an entirely masked graph-padding tile well-defined.
    m = tl.full((), -1.0e30, tl.float32)
    z = tl.full((), 0.0, tl.float32)
    o = tl.full((BLOCK_V,), 0.0, tl.float32)
    for tile in range(stride // BLOCK_T):
        token = split * stride + tile * BLOCK_T + offsets
        logical = tl.load(Positions + history + token, token < WIDTH, -1)
        valid = (req >= 0) & (logical >= 0) & (logical <= pos)
        slot = tl.load(Slots + history + token, valid, -1).to(tl.int64)
        valid &= slot >= 0
        page = slot // PAGE_SIZE
        within = slot % PAGE_SIZE
        key = tl.load(K + page[:, None] * K0 + within[:, None] * K1 + kh * K2
                      + ki[None, :] * K3, valid[:, None] & (ki[None, :] < D_K), 0)
        score = tl.sum(key.to(tl.float32) * q[None, :], axis=1) * Scale
        score = tl.where(valid, score, -1.0e30)
        new_m = tl.maximum(m, tl.max(score, axis=0))
        p = tl.where(valid, tl.exp(score - new_m), 0.0)
        old_scale = tl.exp(m - new_m)
        value = tl.load(V + page[:, None] * V0 + within[:, None] * V1 + kh * V2
                        + vi[None, :] * V3, valid[:, None] & (vi[None, :] < D_V), 0)
        o = o * old_scale + tl.sum(p[:, None] * value.to(tl.float32), axis=0)
        z = z * old_scale + tl.sum(p, axis=0)
        m = new_m

    off = (qi * N_HEADS + qh) * SPLITS + split
    tl.store(Partial + off * D_V + vi, o, vi < D_V)
    tl.store(Normalizer + off, z)
    tl.store(Maxima + off, m)


@triton.jit
def _combine(Partial, Normalizer, Maxima, Out, Lse,
             H: tl.constexpr, D: tl.constexpr, SPLITS: tl.constexpr,
             BLOCK_D: tl.constexpr):
    row = tl.program_id(0) * H + tl.program_id(1)
    si = tl.arange(0, SPLITS)
    di = tl.arange(0, BLOCK_D)
    off = row * SPLITS + si
    m = tl.load(Maxima + off)
    z = tl.load(Normalizer + off)
    top = tl.max(m, axis=0)
    weights = tl.exp(m - top)
    den = tl.sum(weights * z, axis=0)
    partial = tl.load(Partial + off[:, None] * D + di[None, :], di[None, :] < D, 0)
    value = tl.sum(partial * weights[:, None], axis=0) / tl.where(den > 0, den, 1)
    tl.store(Out + row * D + di, value, di < D)
    tl.store(Lse + row, tl.where(den > 0, top + tl.log(den), -float("inf")))


def indexed_attention(query, keys, values, logical, physical, query_positions,
                      query_requests, scale):
    """Attend to selected history in actual absolute coordinates.

    query is [packed-query, query-head, key-dim]. Keys and values are
    [page, token-in-page, KV-head, channel]. Logical and physical indices
    are contiguous [request, KV-head, history+private-suffix]. The caller
    owns policy and must supply at least the current token for live queries.
    A padded query's request is -1, or its position is negative.
    """
    assert query.is_cuda and query.dtype == keys.dtype == values.dtype == torch.bfloat16
    assert keys.ndim == values.ndim == 4 and keys.shape[:3] == values.shape[:3]
    assert logical.shape == physical.shape and logical.ndim == 3
    assert logical.is_contiguous() and physical.is_contiguous()
    assert query_positions.is_contiguous() and query_requests.is_contiguous()
    packed, heads, dk = query.shape
    _, page_size, kv_heads, key_dim = keys.shape
    dv = values.shape[-1]
    width = logical.shape[-1]
    assert key_dim == dk and heads % kv_heads == 0 and logical.shape[1] == kv_heads
    assert query_positions.shape == query_requests.shape == (packed,)
    assert 0 < width <= 2052
    splits = 8
    partial = torch.empty((packed, heads, splits, dv), device=query.device, dtype=torch.float32)
    normalizer = torch.empty((packed, heads, splits), device=query.device, dtype=torch.float32)
    maxima = torch.empty_like(normalizer)
    out = torch.empty((packed, heads, dv), device=query.device, dtype=query.dtype)
    lse = torch.empty((packed, heads), device=query.device, dtype=torch.float32)
    _partials[(packed, heads, splits)](
        query, keys, values, logical, physical, query_positions, query_requests,
        partial, normalizer, maxima, scale, *query.stride(), *keys.stride(), *values.stride(),
        heads, kv_heads, page_size, dk, dv, width, splits,
        triton.next_power_of_2(dk), triton.next_power_of_2(dv), 8, num_warps=4,
    )
    _combine[(packed, heads)](partial, normalizer, maxima, out, lse, heads, dv,
                             splits, triton.next_power_of_2(dv), num_warps=4)
    return out, lse
