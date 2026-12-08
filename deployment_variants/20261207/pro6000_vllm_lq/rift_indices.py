"""RIFT-F token selection in the logical coordinates of vLLM's paged KV.

These functions keep the target/draft page tables untouched. An attention
backend must consume the returned token indices separately from its KV writes.
"""

import torch


BUDGET = 2048
RECENT = 1024
REMOTE = BUDGET - RECENT
RANK_BLOCK = 128
REFRESH_INTERVAL = 128


def accepted_target_rows(query, positions, sample_rows, query_starts, seq_lens,
                         rejected):
    """Select the query that produced each last accepted target logit.

    The padded vLLM proposer returns sample_rows after subtracting rejected
    candidates. The sampled next token itself has not run a target forward.
    """
    rows = sample_rows.long()
    lengths = seq_lens - rejected
    torch._assert_async(((rows >= query_starts[:-1]) &
                         (rows < query_starts[1:])).all())
    selected_positions = positions.index_select(0, rows)
    torch._assert_async((selected_positions + 1 == lengths).all())
    return query.index_select(0, rows), selected_positions, lengths


def paged_slots(block_table, positions, block_size):
    """Map [request, ..., token] logical indices to physical token slots."""
    assert block_table.ndim == 2 and positions.shape[0] == block_table.shape[0]
    valid = positions >= 0
    pos = positions.clamp_min(0).flatten(1).long()
    pages = block_table.gather(1, pos // block_size).view(positions.shape)
    return torch.where(valid, pages.long() * block_size + positions % block_size, -1)


def top_remote_blocks(scores):
    """Rank old blocks by actual mean and fill exactly 1024 token positions."""
    assert scores.ndim == 2 and scores.shape[1] >= REMOTE
    heads, old = scores.shape
    blocks = (old + RANK_BLOCK - 1) // RANK_BLOCK
    block_start = torch.arange(blocks, device=scores.device) * RANK_BLOCK
    sizes = (old - block_start).clamp(max=RANK_BLOCK)
    vals = torch.nn.functional.pad(scores, (0, blocks * RANK_BLOCK - old))
    means = vals.view(heads, blocks, RANK_BLOCK).sum(-1) / sizes
    order = means.argsort(dim=-1, descending=True, stable=True)
    offset = torch.arange(RANK_BLOCK, device=scores.device)
    picked = (order[:, : REMOTE // RANK_BLOCK + 2, None] * RANK_BLOCK + offset)
    picked = picked.flatten(1)
    valid_first = (picked >= old).long().argsort(dim=-1, stable=True)
    return picked.gather(1, valid_first[:, :REMOTE]).sort(-1).values


@torch.inference_mode()
def rank_remote(query, positions, key_cache, page_table, history, scale, tile=4096):
    """Select from one request using post-RoPE GQA or absorbed MLA query.

    key_cache is [page, token-in-page, kv-head, dim]. Normalize every query
    against its complete causal history, then average importance across the
    query heads sharing each KV head. For generation query has one row. The
    original prefill policy uses the final 64 committed draft query rows.
    """
    observations, query_heads, dim = query.shape
    _, page_size, key_heads, key_dim = key_cache.shape
    assert observations in (1, 64) and positions.numel() == observations
    assert query_heads % key_heads == 0 and key_dim == dim
    assert history > BUDGET and page_table.ndim == 1
    device = query.device
    old = history - RECENT
    logical = torch.arange(history, device=device)
    pages = page_table[logical // page_size].long()
    offsets = logical % page_size
    groups = query_heads // key_heads
    scores = torch.empty((key_heads, old), dtype=torch.float32, device=device)

    for key_head in range(key_heads):
        q = query[:, key_head * groups : (key_head + 1) * groups].reshape(-1, dim)

        def logits(start, end):
            k = key_cache[pages[start:end], offsets[start:end], key_head]
            if q.is_cuda and q.dtype == k.dtype == torch.bfloat16:
                values = torch.mm(q, k.T, out_dtype=torch.float32)
            else:
                values = q.float() @ k.float().T
            values = values.view(observations, groups, end - start) * scale
            future = logical[start:end][None, :] > positions[:, None]
            return values.masked_fill(future[:, None, :], -torch.inf)

        norm = torch.full((observations, groups), -torch.inf, device=device)
        for start in range(0, history, tile):
            values = logits(start, min(start + tile, history))
            norm = norm.logaddexp(values.logsumexp(dim=-1))
        for start in range(0, old, tile):
            end = min(start + tile, old)
            mass = (logits(start, end) - norm[..., None]).exp()
            scores[key_head, start:end] = mass.sum((0, 1)) / groups

    torch._assert_async(torch.isfinite(scores).all())
    return top_remote_blocks(scores)


def visible_positions(history, seq_lens, remote, suffix=4):
    """Build [request, KV head, token] reads with -1 for padded entries.

    history counts committed historical positions; seq_lens may additionally
    include the current packed verification/draft suffix. Consumers also mask
    positions beyond each query's own absolute position.
    """
    assert remote.ndim == 3 and remote.shape[-1] == REMOTE
    assert history.shape == seq_lens.shape == remote.shape[:1]
    assert 0 <= suffix <= 4
    torch._assert_async(((history >= 0) & (seq_lens >= history) &
                         (seq_lens <= history + suffix)).all())
    h = history[:, None, None]
    committed = h.clamp(max=BUDGET)
    ranks = torch.arange(BUDGET + suffix, device=remote.device)
    recent = h - BUDGET + ranks
    old_or_recent = torch.cat((remote, recent[..., REMOTE:].expand(
        -1, remote.shape[1], -1)), dim=-1)
    logical = torch.where(h > BUDGET, old_or_recent, ranks)
    logical = torch.where(ranks >= committed, h + ranks - committed, logical)
    available = committed + (seq_lens - history)[:, None, None]
    return torch.where(ranks < available, logical, -1)


def next_refresh_length(committed, due=None):
    """Anchor after initial selection, retain the stride when a round crosses it."""
    if due is None:
        return committed + REFRESH_INTERVAL
    assert committed >= due
    return due + REFRESH_INTERVAL * (1 + (committed - due) // REFRESH_INTERVAL)
