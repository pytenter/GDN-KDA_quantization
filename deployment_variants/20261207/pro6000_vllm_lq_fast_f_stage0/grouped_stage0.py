"""GDN stage-zero prototype sharing each indexed KV tile across four queries.

The existing ``pro6000_vllm_lq_fast_f`` directory must be on PYTHONPATH for
the split reduction. This module only implements the four-position GDN draft
pass. The other draft passes still use the original attention implementation.
"""

import torch
import triton
import triton.language as tl

from grouped_draft_attention import _combine


@triton.jit
def _stage0_partials(
    Q, K, V, Logical, Physical, QueryPositions, QueryRequests,
    Partial, Normalizer, Maxima, Scale,
    Q0: tl.constexpr, Q1: tl.constexpr, Q2: tl.constexpr,
    K0: tl.constexpr, K1: tl.constexpr, K2: tl.constexpr, K3: tl.constexpr,
    V0: tl.constexpr, V1: tl.constexpr, V2: tl.constexpr, V3: tl.constexpr,
    REQUESTS: tl.constexpr, PAGES: tl.constexpr, PAGE_SIZE: tl.constexpr,
    WIDTH: tl.constexpr, SPLITS: tl.constexpr, COMPENSATE: tl.constexpr,
):
    request, kv_head, split = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    lane = tl.arange(0, 16)
    query_row = request * 4 + lane // 4
    query_head = kv_head * 4 + lane % 4
    pos = tl.load(QueryPositions + query_row)
    requested = tl.load(QueryRequests + query_row)
    declared = (requested >= 0) & (requested < REQUESTS)
    tl.device_assert((~declared) | (requested == request),
                     "Stage zero requires four packed candidate rows per request")
    query_valid = (requested == request) & (pos >= 0)
    last_pos = tl.max(tl.where(query_valid, pos, -1), axis=0)

    token_tile: tl.constexpr = 32
    key_tile: tl.constexpr = 64
    dim: tl.constexpr = 256
    query_offset = query_row * Q0 + query_head * Q1
    index_offset = (request * 4 + kv_head) * WIDTH
    tokens = tl.arange(0, token_tile)
    ki = tl.arange(0, key_tile)
    vi = tl.arange(0, dim)

    tiles: tl.constexpr = tl.cdiv(WIDTH, token_tile)
    start = split * tiles // SPLITS
    end = (split + 1) * tiles // SPLITS
    m = tl.full((16,), -1.0e30, tl.float32)
    z = tl.full((16,), 0, tl.float32)
    out = tl.full((16, dim), 0, tl.float32)

    for tile in range(start, end):
        token = tile * token_tile + tokens
        address = index_offset + token
        logical = tl.load(Logical + address, (last_pos >= 0) & (token < WIDTH), -1)
        need = (logical >= 0) & (logical <= last_pos)
        slot = tl.load(Physical + address, need, -1).to(tl.int64)
        need &= (slot >= 0) & (slot < PAGES * PAGE_SIZE)
        page, within = slot // PAGE_SIZE, slot % PAGE_SIZE
        # Native Qwen storage is strided in [page, token, head, channel]
        # coordinates after splitting the original [page, head, token, 2D].
        if K0 == PAGE_SIZE * K1:
            key_base = slot * K1 + kv_head * K2
        else:
            key_base = page * K0 + within * K1 + kv_head * K2
        if V0 == PAGE_SIZE * V1:
            value_base = slot * V1 + kv_head * V2
        else:
            value_base = page * V0 + within * V1 + kv_head * V2

        score = tl.full((16, token_tile), 0, tl.float32)
        for chunk in tl.static_range(dim // key_tile):
            channel = chunk * key_tile + ki
            q = tl.load(Q + query_offset[:, None] + channel[None, :] * Q2,
                        query_valid[:, None], 0)
            k = tl.load(K + key_base[:, None] + channel[None, :] * K3,
                        need[:, None], 0)
            score = tl.dot(q, tl.trans(k), score)

        # All candidates use the same loaded K/V tile, but every row has its
        # own absolute causal boundary, including a candidate in the suffix.
        mask = query_valid[:, None] & need[None, :] & (logical[None, :] <= pos[:, None])
        score = tl.where(mask, score * Scale, -1.0e30)
        new_m = tl.maximum(m, tl.max(score, axis=1))
        p = tl.where(mask, tl.exp(score - new_m[:, None]), 0)
        old_scale = tl.exp(m - new_m)
        v = tl.load(V + value_base[:, None] + vi[None, :] * V3, need[:, None], 0)
        p_bf16 = p.to(tl.bfloat16)
        out = tl.dot(p_bf16, v, out * old_scale[:, None])
        if COMPENSATE:
            residual = (p - p_bf16.to(tl.float32)).to(tl.bfloat16)
            out = tl.dot(residual, v, out)
        z = z * old_scale + tl.sum(p, axis=1)
        m = new_m

    partial_row = (query_row * 16 + query_head) * SPLITS + split
    tl.store(Partial + partial_row[:, None] * dim + vi[None, :], out)
    tl.store(Normalizer + partial_row, z)
    tl.store(Maxima + partial_row, m)


def indexed_attention(query, keys, values, logical, physical, query_positions,
                      query_requests, scale, *, compensate=False):
    """Return [packed query, 16, 256] BF16 output and per-head FP32 LSE.

    This entry point requires the native stage-zero layout: exactly four
    packed rows for each request in index-table order. A row with a negative
    position or an invalid request ID produces zero output and LSE -inf.
    Cache strides and absolute logical positions retain their original values.
    The host only inspects tensor metadata, so launch does not read device data.
    """
    assert query.is_cuda and query.dtype == keys.dtype == values.dtype == torch.bfloat16
    assert query.ndim == 3 and query.shape[1:] == (16, 256)
    assert keys.shape == values.shape and keys.ndim == 4 and keys.shape[2:] == (4, 256)
    assert keys.device == values.device == query.device
    assert logical.ndim == 3 and logical.shape == physical.shape and logical.shape[1] == 4
    requests, kv_heads, width = logical.shape
    packed, heads, dim = query.shape
    pages, page_size = keys.shape[:2]
    assert packed == requests * 4 and pages > 0 and page_size > 0 and width > 0
    assert query_positions.shape == query_requests.shape == (packed,)
    for index in (logical, physical, query_positions, query_requests):
        assert index.device == query.device and index.is_contiguous()
        assert index.dtype in (torch.int32, torch.int64)

    output = query.new_empty((packed, heads, dim))
    lse = query.new_empty((packed, heads), dtype=torch.float32)
    if not packed:
        return output, lse

    # Retain the deployed split schedule and reduction as numerical controls.
    work = triton.next_power_of_2(triton.cdiv(160, packed * kv_heads))
    splits = min(max(4, min(32, work)), triton.next_power_of_2(triton.cdiv(width, 32)))
    partial = query.new_empty((packed, heads, splits, dim), dtype=torch.float32)
    normalizer = query.new_empty((packed, heads, splits), dtype=torch.float32)
    maxima = torch.empty_like(normalizer)
    _stage0_partials[(requests, kv_heads, splits)](
        query, keys, values, logical, physical, query_positions, query_requests,
        partial, normalizer, maxima, scale, *query.stride(), *keys.stride(), *values.stride(),
        requests, pages, page_size, width, splits, compensate, num_warps=4, num_stages=1,
    )
    _combine[(packed * heads,)](partial, normalizer, maxima, output, lse, dim, splits,
                                dim, num_warps=4)
    return output, lse
