"""Paged GDN target verification with 16-way grouped split-KV.

Port of the two-stage layout used by SGLang verify_mla.py
(SHA256 d8616b1648293df806c57e46b1caaecfe31529a01f2e2a78c864cdf1fe7c77ce).
The vLLM cache already contains candidate K/V at their canonical slots. Use
its page table for both the grouped prefix and the four-position suffix.
"""

import torch
import triton
import triton.language as tl


SPLITS = 16
TOKEN_TILE = 64


@triton.jit
def _prefix(
    Q, K, V, Starts, Lengths, Pages, Partial, Normalizer, Maxima, Scale,
    Q_ROWS: tl.constexpr, Q0: tl.constexpr, Q1: tl.constexpr, Q2: tl.constexpr,
    K0: tl.constexpr, K1: tl.constexpr, K2: tl.constexpr, K3: tl.constexpr,
    V0: tl.constexpr, V1: tl.constexpr, V2: tl.constexpr, V3: tl.constexpr,
    B0: tl.constexpr, B1: tl.constexpr, S0: tl.constexpr, L0: tl.constexpr,
    PAGE_SIZE: tl.constexpr, PAGE_ROWS: tl.constexpr, PAGE_COLS: tl.constexpr,
    NS: tl.constexpr, BT: tl.constexpr,
):
    request, kv_head, split = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    q_start = tl.load(Starts + request * S0)
    q_end = tl.load(Starts + (request + 1) * S0)
    q_count = tl.minimum(tl.maximum(q_end - q_start, 0), 4)
    history = tl.maximum(tl.load(Lengths + request * L0) - q_count, 0)
    lanes = tl.arange(0, 16)
    candidate = lanes % 4
    head = kv_head * 4 + lanes // 4
    dim = tl.arange(0, 256)
    token_offsets = tl.arange(0, BT)
    q_row = q_start + candidate
    q_valid = (candidate < q_count) & (q_row >= 0) & (q_row < Q_ROWS)

    active = tl.minimum(tl.cdiv(history, BT), NS)
    extent = history // tl.maximum(active, 1)
    begin = split * extent
    end = tl.where(split + 1 == active, history, begin + extent)
    m = tl.full((16,), -1.0e30, tl.float32)
    z = tl.full((16,), 0, tl.float32)
    acc = tl.full((16, 256), 0, tl.float32)

    if split < active and q_count > 0:
        q = tl.load(Q + q_row[:, None] * Q0 + head[:, None] * Q1 + dim[None, :] * Q2,
                    q_valid[:, None], 0)
        for start in tl.range(begin, end, BT):
            token = start + token_offsets
            valid = token < end
            # At most two cache pages cover a tile. Most tiles load one page
            # ID, including the common case with the native 544-token pages.
            page_index = start // PAGE_SIZE
            page_start = start % PAGE_SIZE
            ahead = page_start + token_offsets
            crosses = ahead >= PAGE_SIZE
            page = tl.load(Pages + request * B0 + page_index * B1,
                           page_index < PAGE_COLS, -1).to(tl.int64)
            next_valid = (page_start + BT > PAGE_SIZE) & (start + PAGE_SIZE - page_start < end)
            next_page = tl.load(Pages + request * B0 + (page_index + 1) * B1,
                                next_valid & (page_index + 1 < PAGE_COLS), -1).to(tl.int64)
            page = tl.where(crosses, next_page, page)
            offset = tl.where(crosses, ahead - PAGE_SIZE, ahead)
            valid &= (page >= 0) & (page < PAGE_ROWS)
            k_base = page * K0 + offset * K1 + kv_head * K2
            v_base = page * V0 + offset * V1 + kv_head * V2
            k = tl.load(K + dim[:, None] * K3 + k_base[None, :], valid[None, :], 0)
            score = tl.dot(q, k) * Scale
            mask = q_valid[:, None] & valid[None, :]
            score = tl.where(mask, score, -1.0e30)
            new_m = tl.maximum(m, tl.max(score, axis=1))
            p = tl.where(mask, tl.exp(score - new_m[:, None]), 0)
            old_scale = tl.exp(m - new_m)
            v = tl.load(V + v_base[:, None] + dim[None, :] * V3, valid[:, None], 0)
            acc = tl.dot(p.to(tl.bfloat16), v, acc * old_scale[:, None])
            z = z * old_scale + tl.sum(p, axis=1)
            m = new_m

    # Keep padding and empty splits initialized for the same static graph grid.
    last = ((request * 16 + head) * NS + split) * 4 + candidate
    tl.store(Partial + last[:, None] * 256 + dim[None, :], acc)
    tl.store(Normalizer + last, z)
    tl.store(Maxima + last, m)


@triton.jit
def _finalize(
    Q, K, V, Starts, Lengths, Pages, Partial, Normalizer, Maxima, Output, Scale,
    Q_ROWS: tl.constexpr, Q0: tl.constexpr, Q1: tl.constexpr, Q2: tl.constexpr,
    K0: tl.constexpr, K1: tl.constexpr, K2: tl.constexpr, K3: tl.constexpr,
    V0: tl.constexpr, V1: tl.constexpr, V2: tl.constexpr, V3: tl.constexpr,
    B0: tl.constexpr, B1: tl.constexpr, S0: tl.constexpr, L0: tl.constexpr,
    PAGE_SIZE: tl.constexpr, PAGE_ROWS: tl.constexpr, PAGE_COLS: tl.constexpr,
    O0: tl.constexpr, O1: tl.constexpr, O2: tl.constexpr,
    NS: tl.constexpr, BT: tl.constexpr,
):
    request, head = tl.program_id(0), tl.program_id(1)
    q_start = tl.load(Starts + request * S0)
    q_end = tl.load(Starts + (request + 1) * S0)
    q_count = tl.minimum(tl.maximum(q_end - q_start, 0), 4)
    seq_len = tl.load(Lengths + request * L0)
    history = tl.maximum(seq_len - q_count, 0)
    active = tl.minimum(tl.cdiv(history, BT), NS)
    candidate = tl.arange(0, 4)
    q_row = q_start + candidate
    valid = (candidate < q_count) & (q_row >= 0) & (q_row < Q_ROWS)
    dim = tl.arange(0, 256)
    m = tl.full((4,), -1.0e30, tl.float32)
    z = tl.full((4,), 0, tl.float32)
    acc = tl.full((4, 256), 0, tl.float32)

    for split in range(active):
        last = ((request * 16 + head) * NS + split) * 4 + candidate
        sm = tl.load(Maxima + last)
        sz = tl.load(Normalizer + last)
        values = tl.load(Partial + last[:, None] * 256 + dim[None, :])
        new_m = tl.maximum(m, sm)
        alpha, beta = tl.exp(m - new_m), tl.exp(sm - new_m)
        acc = acc * alpha[:, None] + values * beta[:, None]
        z = z * alpha + sz * beta
        m = new_m

    q = tl.load(Q + q_row[:, None] * Q0 + head * Q1 + dim[None, :] * Q2, valid[:, None], 0)
    position = history + candidate
    page_index = position // PAGE_SIZE
    page = tl.load(Pages + request * B0 + page_index * B1,
                   valid & (position < seq_len) & (page_index < PAGE_COLS), -1).to(tl.int64)
    kv_valid = valid & (page >= 0) & (page < PAGE_ROWS)
    offset = position % PAGE_SIZE
    kv_head = head // 4
    k_base = page * K0 + offset * K1 + kv_head * K2
    v_base = page * V0 + offset * V1 + kv_head * V2
    k = tl.load(K + k_base[:, None] + dim[None, :] * K3, kv_valid[:, None], 0)
    v = tl.load(V + v_base[:, None] + dim[None, :] * V3, kv_valid[:, None], 0)

    # Candidate row i attends to the full old prefix and suffix rows 0..i.
    score = tl.sum(q[:, None, :].to(tl.float32) * k[None, :, :].to(tl.float32), axis=2) * Scale
    causal = valid[:, None] & kv_valid[None, :] & (candidate[:, None] >= candidate[None, :])
    score = tl.where(causal, score, -1.0e30)
    top = tl.maximum(m, tl.max(score, axis=1))
    prefix_weight = tl.exp(m - top)
    p = tl.where(causal, tl.exp(score - top[:, None]), 0)
    out = acc * prefix_weight[:, None] + tl.sum(p[:, :, None] * v[None, :, :].to(tl.float32), axis=1)
    den = z * prefix_weight + tl.sum(p, axis=1)
    out /= tl.where(den > 0, den, 1)[:, None]
    tl.store(Output + q_row[:, None] * O0 + head * O1 + dim[None, :] * O2, out, valid[:, None])


def target_attention(query, keys, values, query_start_loc, seq_lens, block_table,
                     scale, *, out=None):
    """Run BF16 causal GDN verification over vLLM's full paged K/V history.

    Packed queries have up to four contiguous positions per request. ``seq_lens``
    includes these suffix positions, and the caller has already performed the
    original BF16 KV cache write. The returned output can alias ``out``.
    """
    assert query.is_cuda and query.dtype == keys.dtype == values.dtype == torch.bfloat16
    assert query.ndim == 3 and query.shape[1:] == (16, 256)
    assert keys.ndim == 4 and keys.shape == values.shape and keys.shape[2:] == (4, 256)
    assert block_table.ndim == 2 and seq_lens.ndim == query_start_loc.ndim == 1
    requests, page_cols = block_table.shape
    pages, page_size = keys.shape[:2]
    assert page_size >= TOKEN_TILE and pages > 0 and page_cols > 0 and requests > 0
    assert seq_lens.shape == (requests,) and query_start_loc.shape == (requests + 1,)
    assert 0 < query.shape[0] <= requests * 4
    for idx in (query_start_loc, seq_lens, block_table):
        assert idx.device == query.device and idx.dtype in (torch.int32, torch.int64)
    assert keys.device == values.device == query.device
    if out is None:
        out = torch.zeros_like(query)
    assert out.shape == query.shape and out.dtype == query.dtype and out.device == query.device

    workspace_shape = (requests, 16, SPLITS, 4)
    partial = query.new_empty((*workspace_shape, 256), dtype=torch.float32)
    normalizer = query.new_empty(workspace_shape, dtype=torch.float32)
    maximum = torch.empty_like(normalizer)
    tensors = (query, keys, values, query_start_loc, seq_lens, block_table, partial, normalizer, maximum)
    geometry = (query.shape[0], *query.stride(), *keys.stride(), *values.stride(),
                *block_table.stride(), query_start_loc.stride(0), seq_lens.stride(0),
                page_size, pages, page_cols)
    _prefix[(requests, 4, SPLITS)](*tensors, scale, *geometry, SPLITS, TOKEN_TILE,
                                  num_warps=8, num_stages=1)
    _finalize[(requests, 16)](*tensors, out, scale, *geometry, *out.stride(), SPLITS, TOKEN_TILE,
                              num_warps=4, num_stages=1)
    return out
