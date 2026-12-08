"""One physical target K scan for the GDN target-guided refresh only."""

import torch
import triton
import triton.language as tl

from rift_indices import BUDGET, RECENT, top_remote_blocks


@triton.jit(do_not_specialize=["History"])
def _stage_paged_keys(
    Cache, PageTable, Staged, History,
    K0: tl.constexpr, K1: tl.constexpr, K2: tl.constexpr, K3: tl.constexpr,
    TABLE_STRIDE: tl.constexpr, PAGES: tl.constexpr, PAGE_SIZE: tl.constexpr,
    TOKENS: tl.constexpr, DIM: tl.constexpr,
):
    head = tl.program_id(1)
    pos = tl.program_id(0) * TOKENS + tl.arange(0, TOKENS)
    channel = tl.arange(0, DIM)
    active = pos < History
    page = tl.load(PageTable + (pos // PAGE_SIZE) * TABLE_STRIDE, active, -1).to(tl.int64)
    valid = (page >= 0) & (page < PAGES)
    tl.device_assert(~active | valid, "Invalid target page in the committed GDN history")
    offset = page * K0 + (pos % PAGE_SIZE) * K1 + head * K2
    values = tl.load(Cache + offset[:, None] + channel[None, :] * K3,
                     (active & valid)[:, None], 0)
    destination = (head * History + pos[:, None]) * DIM + channel[None, :]
    tl.store(Staged + destination, values, active[:, None])


def _masked_logits(query, keys, start, end, future, scale):
    # Match the original head-local GEMM shape, BF16 inputs and FP32 GEMM
    # output. Preserve the order of scaling and causal masking.
    values = torch.mm(query, keys[start:end].T, out_dtype=torch.float32)
    values = values.view(1, 4, end - start) * scale
    return values.masked_fill(future[:, None, start:end], -torch.inf)


def _gather(key_cache, page_table, history, staged):
    pages, page_size = key_cache.shape[:2]
    page_tile = 16
    _stage_paged_keys[(triton.cdiv(history, page_tile), 4)](
        key_cache, page_table, staged, history, *key_cache.stride(), page_table.stride(0),
        pages, page_size, page_tile, 256, num_warps=4,
    )


@torch.inference_mode()
def warm_target_gather(key_cache, page_tables, history):
    """Load the actual target-cache kernel and page-table alignments before timing."""
    staged = key_cache.new_empty((4, history, 256))
    warmed = set()
    for page_table in page_tables:
        alignment = page_table.data_ptr() % 64
        if alignment not in warmed:
            _gather(key_cache, page_table, history, staged)
            warmed.add(alignment)
    return len(warmed)


@torch.inference_mode()
def rank_remote(query, positions, key_cache, page_table, history, scale, tile=4096,
                *, return_diagnostics=False):
    """Rank the 1,024 remote GDN positions with the frozen full-history denominator.

    This entry is for one post-RoPE target query [1, 16, 256] and BF16 keys
    [page, token, 4, 256]. First stage the logical target K exactly once.
    Full tiles populated while normalizing are already the legacy logits
    needed for ranking. A tile clipped by the recent-window boundary has a
    different GEMM shape in the old scorer. Recompute just that GEMM from
    staged BF16 values so the numerical behavior near ties stays comparable.
    The original token mass reduction and stable block order are retained.
    """
    assert query.is_cuda and query.shape == (1, 16, 256)
    assert query.dtype == key_cache.dtype == torch.bfloat16
    assert key_cache.ndim == 4 and key_cache.shape[2:] == (4, 256)
    pages, page_size = key_cache.shape[:2]
    assert pages > 0 and page_size > 0 and history > BUDGET and tile > 0
    assert positions.shape == (1,) and page_table.ndim == 1
    assert page_table.numel() >= triton.cdiv(history, page_size)
    for tensor in (positions, key_cache, page_table):
        assert tensor.device == query.device

    staged = query.new_empty((4, history, 256))
    _gather(key_cache, page_table, history, staged)
    old = history - RECENT
    logical = torch.arange(history, device=query.device)
    future = logical[None, :] > positions[:, None]
    token_scores = torch.empty((4, old), dtype=torch.float32, device=query.device)
    for head in range(4):
        q = query[0, head * 4 : (head + 1) * 4]
        keys = staged[head]
        norm = torch.full((1, 4), -torch.inf, dtype=torch.float32, device=query.device)
        reusable_logits = []
        for start in range(0, history, tile):
            end = min(start + tile, history)
            logits = _masked_logits(q, keys, start, end, future, scale)
            norm = norm.logaddexp(logits.logsumexp(dim=-1))
            if end <= old:
                reusable_logits.append(logits)
        for index, start in enumerate(range(0, old, tile)):
            end = min(start + tile, old)
            logits = (reusable_logits[index] if index < len(reusable_logits)
                      else _masked_logits(q, keys, start, end, future, scale))
            token_scores[head, start:end] = (logits - norm[..., None]).exp().sum((0, 1)) / 4

    torch._assert_async(torch.isfinite(token_scores).all())
    selected = top_remote_blocks(token_scores)
    if not return_diagnostics:
        return selected
    return selected, dict(token_scores=token_scores, paged_key_head_positions=4 * history,
                          staged_key_bytes=staged.numel() * staged.element_size(),
                          full_gemm_calls=4 * triton.cdiv(history, tile),
                          tail_gemm_calls=4 * int(old % tile != 0),
                          reused_old_logit_positions=old - old % tile)
