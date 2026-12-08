"""One physical MLA key scan for Ling's accepted-target-query refresh."""

import torch
import triton
import triton.language as tl

from rift_indices import BUDGET, RECENT, top_remote_blocks


@triton.jit(do_not_specialize=["length"])
def _stage_mla_keys(Cache, Table, Staged, length,
                    CACHE_PAGE: tl.constexpr, CACHE_TOKEN: tl.constexpr,
                    CACHE_DIM: tl.constexpr, TABLE_STRIDE: tl.constexpr,
                    PAGES: tl.constexpr, PAGE_SIZE: tl.constexpr, DIM: tl.constexpr,
                    ROWS: tl.constexpr, CHANNELS: tl.constexpr):
    pos = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    col = tl.program_id(1) * CHANNELS + tl.arange(0, CHANNELS)
    active = pos < length
    page = tl.load(Table + (pos // PAGE_SIZE) * TABLE_STRIDE, active, -1).to(tl.int64)
    valid = (page >= 0) & (page < PAGES)
    tl.device_assert(~active | valid, "Invalid page in the committed Ling MLA history")
    addr = page * CACHE_PAGE + pos % PAGE_SIZE * CACHE_TOKEN
    tile = tl.load(Cache + addr[:, None] + col[None, :] * CACHE_DIM,
                   (active & valid)[:, None] & (col[None, :] < DIM), 0)
    tl.store(Staged + pos[:, None] * DIM + col[None, :], tile,
             active[:, None] & (col[None, :] < DIM))


def stage_keys(cache, table, length, out):
    pages, page_size, heads, dim = cache.shape
    assert heads == 1 and dim == 576 and out.shape == (length, dim)
    rows, channels = 16, 128
    _stage_mla_keys[(triton.cdiv(length, rows), triton.cdiv(dim, channels))](
        cache, table, out, length, cache.stride(0), cache.stride(1), cache.stride(3),
        table.stride(0), pages, page_size, dim, rows, channels, num_warps=4,
    )


@torch.inference_mode()
def warm(cache, tables, length):
    staged = cache.new_empty((length, 576))
    seen = set()
    for table in tables:
        alignment = table.data_ptr() % 64
        if alignment not in seen:
            stage_keys(cache, table, length, staged)
            seen.add(alignment)
    return len(seen)


@torch.inference_mode()
def rank_remote(query, positions, cache, page_table, history, scale, tile=4096):
    assert history > BUDGET and query.shape == (1, 16, 576) and positions.shape == (1,)
    assert query.dtype == cache.dtype == torch.bfloat16 and query.is_cuda and cache.is_cuda
    assert page_table.ndim == 1 and page_table.numel() >= triton.cdiv(history, cache.shape[1])
    staged = query.new_empty((history, 576))
    stage_keys(cache, page_table, history, staged)
    past = history - RECENT
    future = torch.arange(history, device=query.device)[None, :] > positions[:, None]
    q = query.reshape(16, 576)

    def logits(start, end):
        score = torch.mm(q, staged[start:end].T, out_dtype=torch.float32)
        return (score.view(1, 16, end - start) * scale).masked_fill(future[:, None, start:end], -torch.inf)

    norm = torch.full((1, 16), -torch.inf, device=query.device, dtype=torch.float32)
    old_tiles = []
    for start in range(0, history, tile):
        end = min(start + tile, history)
        values = logits(start, end)
        norm = norm.logaddexp(values.logsumexp(dim=-1))
        if end <= past:
            old_tiles.append(values)
    scores = torch.empty((1, past), device=query.device, dtype=torch.float32)
    for index, start in enumerate(range(0, past, tile)):
        end = min(start + tile, past)
        # The clipped tail retains the reference GEMM shape and rounding.
        values = old_tiles[index] if index < len(old_tiles) else logits(start, end)
        scores[0, start:end] = (values - norm[..., None]).exp().sum((0, 1)) / 16
    torch._assert_async(torch.isfinite(scores).all())
    return top_remote_blocks(scores)
