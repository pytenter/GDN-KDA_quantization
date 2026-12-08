"""Grouped BF16 indexed attention for Qwen GQA and absorbed Ling MLA."""

import torch
import triton
import triton.language as tl


@triton.jit
def _grouped_partials(
    Q, K, V, Logical, Physical, QueryPositions, QueryRequests,
    Partial, Normalizer, Maxima, Scale,
    Q0: tl.constexpr, Q1: tl.constexpr, Q2: tl.constexpr,
    K0: tl.constexpr, K1: tl.constexpr, K2: tl.constexpr, K3: tl.constexpr,
    V0: tl.constexpr, V1: tl.constexpr, V2: tl.constexpr, V3: tl.constexpr,
    H: tl.constexpr, KVH: tl.constexpr, HEAD_GROUP: tl.constexpr,
    REQUESTS: tl.constexpr, PAGES: tl.constexpr, PAGE_SIZE: tl.constexpr,
    DK: tl.constexpr, DV: tl.constexpr, WIDTH: tl.constexpr, SPLITS: tl.constexpr,
    BH: tl.constexpr, BT: tl.constexpr, BK: tl.constexpr, BV: tl.constexpr,
    COMPENSATE: tl.constexpr,
):
    qi, kh, split = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    req = tl.load(QueryRequests + qi)
    pos = tl.load(QueryPositions + qi)
    request_valid = (req >= 0) & (req < REQUESTS) & (pos >= 0)
    head_offset = tl.arange(0, BH)
    head = kh * HEAD_GROUP + head_offset
    head_valid = head_offset < HEAD_GROUP
    vo = tl.arange(0, BV)
    ko = tl.arange(0, BK)
    to = tl.arange(0, BT)
    history = (tl.where(request_valid, req, 0) * KVH + kh) * WIDTH

    # Split in whole tiles so the private suffix does not create a full
    # extra tile in every split when WIDTH is e.g. 2048 + 4.
    tiles: tl.constexpr = tl.cdiv(WIDTH, BT)
    first_tile = split * tiles // SPLITS
    last_tile = (split + 1) * tiles // SPLITS
    m = tl.full((BH,), -1.0e30, tl.float32)
    z = tl.full((BH,), 0, tl.float32)
    out = tl.full((BH, BV), 0, tl.float32)

    for tile in range(first_tile, last_tile):
        token = tile * BT + to
        address = history + token
        position = tl.load(Logical + address, request_valid & (token < WIDTH), -1)
        token_valid = request_valid & (position >= 0) & (position <= pos)
        slot = tl.load(Physical + address, token_valid, -1).to(tl.int64)
        token_valid &= (slot >= 0) & (slot < PAGES * PAGE_SIZE)

        if K0 == PAGE_SIZE * K1:
            key_offset = slot * K1 + kh * K2
        else:
            key_offset = (slot // PAGE_SIZE) * K0 + (slot % PAGE_SIZE) * K1 + kh * K2
        if V0 == PAGE_SIZE * V1:
            value_offset = slot * V1 + kh * V2
        else:
            value_offset = (slot // PAGE_SIZE) * V0 + (slot % PAGE_SIZE) * V1 + kh * V2

        # Each key tile is shared by all query heads in this KV group.
        # Chunking DK avoids allocating a padded 1024-column Ling tile.
        score = tl.full((BH, BT), 0, tl.float32)
        for chunk in tl.static_range(tl.cdiv(DK, BK)):
            dim = chunk * BK + ko
            q = tl.load(Q + qi * Q0 + head[:, None] * Q1 + dim[None, :] * Q2,
                        (request_valid & head_valid[:, None]) & (dim[None, :] < DK), 0)
            k = tl.load(K + key_offset[:, None] + dim[None, :] * K3,
                        token_valid[:, None] & (dim[None, :] < DK), 0)
            score = tl.dot(q, tl.trans(k), score)

        valid = head_valid[:, None] & token_valid[None, :]
        score = tl.where(valid, score * Scale, -1.0e30)
        new_m = tl.maximum(m, tl.max(score, axis=1))
        p = tl.where(valid, tl.exp(score - new_m[:, None]), 0)
        old_scale = tl.exp(m - new_m)
        v = tl.load(V + value_offset[:, None] + vo[None, :] * V3,
                    token_valid[:, None] & (vo[None, :] < DV), 0)
        p_bf16 = p.to(tl.bfloat16)
        out = tl.dot(p_bf16, v, out * old_scale[:, None])
        if COMPENSATE:
            # Optional BF16 residual recovers most of the precision of the
            # scalar FP32 probability-times-value implementation.
            p_error = (p - p_bf16.to(tl.float32)).to(tl.bfloat16)
            out = tl.dot(p_error, v, out)
        z = z * old_scale + tl.sum(p, axis=1)
        m = new_m

    offset = (qi * H + head) * SPLITS + split
    tl.store(Partial + offset[:, None] * DV + vo[None, :], out,
             head_valid[:, None] & (vo[None, :] < DV))
    tl.store(Normalizer + offset, z, head_valid)
    tl.store(Maxima + offset, m, head_valid)


@triton.jit
def _combine(Partial, Normalizer, Maxima, Output, Lse,
             DV: tl.constexpr, SPLITS: tl.constexpr, BV: tl.constexpr):
    row = tl.program_id(0)
    splits = tl.arange(0, SPLITS)
    vo = tl.arange(0, BV)
    offset = row * SPLITS + splits
    maximum = tl.load(Maxima + offset)
    norm = tl.load(Normalizer + offset)
    top = tl.max(maximum, axis=0)
    weights = tl.exp(maximum - top)
    den = tl.sum(weights * norm, axis=0)
    value = tl.load(Partial + offset[:, None] * DV + vo[None, :], vo[None, :] < DV, 0)
    result = tl.sum(value * weights[:, None], axis=0) / tl.where(den > 0, den, 1)
    tl.store(Output + row * DV + vo, result, vo < DV)
    tl.store(Lse + row, tl.where(den > 0, top + tl.log(den), -float("inf")))


def indexed_attention(query, keys, values, logical, physical, query_positions,
                      query_requests, scale, *, compensate=False):
    """Read an indexed absolute history from the original paged BF16 cache.

    ``query`` is [packed query, head, DK]. The possibly strided cache arrays
    are [page, token in page, KV head, dimension]. ``logical`` and ``physical``
    are dense [request, KV head, history + private suffix] index tables. Query
    rows with an invalid request or negative position have zero output and
    LSE -inf. No host reads of index or position data occur during launch.
    """
    assert query.is_cuda and query.dtype == keys.dtype == values.dtype == torch.bfloat16
    assert query.ndim == 3 and keys.ndim == values.ndim == 4
    assert keys.shape[:3] == values.shape[:3] and keys.device == values.device == query.device
    assert logical.ndim == 3 and logical.shape == physical.shape
    packed, heads, dk = query.shape
    pages, page_size, kv_heads, key_dim = keys.shape
    requests, index_heads, width = logical.shape
    dv = values.shape[-1]
    assert key_dim == dk and kv_heads == index_heads and heads % kv_heads == 0
    assert 0 < heads // kv_heads <= 16 and 0 < dk <= 576 and 0 < dv <= 512
    assert pages > 0 and page_size > 0 and requests > 0 and width > 0
    assert query_positions.shape == query_requests.shape == (packed,)
    for index in (logical, physical, query_positions, query_requests):
        assert index.device == query.device and index.is_contiguous()
        assert index.dtype in (torch.int32, torch.int64)

    result = query.new_empty((packed, heads, dv))
    lse = query.new_empty((packed, heads), dtype=torch.float32)
    if packed == 0:
        return result, lse

    token_tile, key_tile = 32, 64
    value_tile = max(16, triton.next_power_of_2(dv))
    work = triton.next_power_of_2(triton.cdiv(160, packed * kv_heads))
    splits = min(max(4, min(32, work)), triton.next_power_of_2(triton.cdiv(width, token_tile)))
    partial = torch.empty((packed, heads, splits, dv), device=query.device, dtype=torch.float32)
    normalizer = torch.empty((packed, heads, splits), device=query.device, dtype=torch.float32)
    maxima = torch.empty_like(normalizer)
    _grouped_partials[(packed, kv_heads, splits)](
        query, keys, values, logical, physical, query_positions, query_requests,
        partial, normalizer, maxima, scale, *query.stride(), *keys.stride(), *values.stride(),
        heads, kv_heads, heads // kv_heads, requests, pages, page_size, dk, dv, width, splits,
        16, token_tile, key_tile, value_tile, compensate, num_warps=4, num_stages=1,
    )
    _combine[(packed * heads,)](partial, normalizer, maxima, result, lse, dv, splits,
                                value_tile, num_warps=4)
    return result, lse
