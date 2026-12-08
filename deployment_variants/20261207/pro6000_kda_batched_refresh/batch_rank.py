"""Device-resident due queue and block ranking over the original paged MLA K."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from rift_indices import BUDGET, RANK_BLOCK, RECENT, REFRESH_INTERVAL, REMOTE


@triton.jit
def _make_queue(Lengths, Due, Active, Count, Last,
                N: tl.constexpr, ROWS: tl.constexpr, MIN_HISTORY: tl.constexpr):
    row = tl.arange(0, ROWS)
    length = tl.load(Lengths + row, row < N, 0)
    due = tl.load(Due + row, row < N, 0)
    ready = (row < N) & (length >= due) & (length > MIN_HISTORY)
    order = tl.sort(tl.where(ready, row, N), descending=False)
    count = tl.sum(ready.to(tl.int32), axis=0)
    tl.store(Active + row, order, row < N)
    tl.store(Count, count)
    tl.store(Last, tl.max(tl.where(ready, row, -1), axis=0))


@triton.jit
def _score_pages(Q, Cache, Table, Lengths, Active, Count, Logits, TileLse, Scale,
                 Q0: tl.constexpr, Q1: tl.constexpr, Q2: tl.constexpr,
                 C0: tl.constexpr, C1: tl.constexpr, C3: tl.constexpr,
                 TABLE_ROW: tl.constexpr, PAGES: tl.constexpr, PAGE: tl.constexpr,
                 CAP: tl.constexpr, NT: tl.constexpr, BT: tl.constexpr,
                 DK: tl.constexpr, BK: tl.constexpr, PROGRAMS: tl.constexpr):
    count = tl.load(Count)
    head = tl.arange(0, 16)
    token = tl.arange(0, BT)
    dim = tl.arange(0, BK)
    for job in range(tl.program_id(0), count * NT, PROGRAMS):
        row = tl.load(Active + job // NT)
        tile = job % NT
        history = tl.load(Lengths + row)
        if tile * BT < history:
            pos = tile * BT + token
            valid = pos < history
            page = tl.load(Table + row * TABLE_ROW + pos // PAGE, valid, -1).to(tl.int64)
            tl.device_assert(~valid | ((page >= 0) & (page < PAGES)), "Invalid committed Ling target page")
            base = page * C0 + pos % PAGE * C1
            score = tl.full((16, BT), 0, tl.float32)
            for k in tl.static_range(tl.cdiv(DK, BK)):
                col = k * BK + dim
                q = tl.load(Q + row * Q0 + head[:, None] * Q1 + col[None, :] * Q2,
                            col[None, :] < DK, 0)
                keys = tl.load(Cache + base[:, None] + col[None, :] * C3,
                               valid[:, None] & (col[None, :] < DK), 0)
                score = tl.dot(q, tl.trans(keys), score)
            score = tl.where(valid[None, :], score * Scale, -float("inf"))
            tl.store(Logits + (row * 16 + head[:, None]) * CAP + pos[None, :], score)
            maximum = tl.max(score, axis=1)
            mass = tl.sum(tl.exp(score - maximum[:, None]), axis=1)
            tl.store(TileLse + (row * 16 + head) * NT + tile, maximum + tl.log(mass))


@triton.jit
def _head_norm(Lengths, Active, Count, TileLse, Norm,
               NT: tl.constexpr, BT: tl.constexpr, TILE_PAD: tl.constexpr):
    i = tl.program_id(0)
    if i < tl.load(Count):
        row = tl.load(Active + i)
        head = tl.arange(0, 16)
        tile = tl.arange(0, TILE_PAD)
        used = tl.cdiv(tl.load(Lengths + row), BT)
        v = tl.load(TileLse + (row * 16 + head[:, None]) * NT + tile[None, :],
                    tile[None, :] < used, -float("inf"))
        maximum = tl.max(v, axis=1)
        norm = maximum + tl.log(tl.sum(tl.exp(v - maximum[:, None]), axis=1))
        tl.store(Norm + row * 16 + head, norm)


@triton.jit
def _block_mass(Lengths, Active, Count, Logits, Norm, Means,
                CAP: tl.constexpr, NT: tl.constexpr, BT: tl.constexpr, RECENT: tl.constexpr,
                PROGRAMS: tl.constexpr):
    count = tl.load(Count)
    head = tl.arange(0, 16)
    position = tl.arange(0, BT)
    for job in range(tl.program_id(0), count * NT, PROGRAMS):
        row = tl.load(Active + job // NT)
        block = job % NT
        old = tl.load(Lengths + row) - RECENT
        if block * BT < old:
            pos = block * BT + position
            x = tl.load(Logits + (row * 16 + head[:, None]) * CAP + pos[None, :],
                        pos[None, :] < old, -float("inf"))
            norm = tl.load(Norm + row * 16 + head)
            probs = libdevice.exp(x - norm[:, None])
            # Keep scalar mean division rounded, especially for a short
            # final block tied with full blocks in the frozen selector.
            mean = tl.div_rn(tl.sum(tl.sum(probs, axis=0), axis=0) * (1.0 / 16.0),
                             tl.minimum(old - block * BT, BT).to(tl.float32))
            tl.store(Means + row * NT + block, mean)


@triton.jit
def _select(Lengths, Due, Active, Count, Last, Means, Selected, Stats, LastHistory, LastIndices,
            NT: tl.constexpr, PAD: tl.constexpr, BT: tl.constexpr, RECENT: tl.constexpr,
            REMOTE: tl.constexpr, INTERVAL: tl.constexpr):
    i = tl.program_id(0)
    count = tl.load(Count)
    if i == 0:
        tl.atomic_add(Stats, count, sem="relaxed")
        tl.atomic_add(Stats + 1, 1, sem="relaxed")
        tl.atomic_add(Stats + 2, (count > 0).to(tl.int32), sem="relaxed")
        tl.atomic_max(Stats + 3, count, sem="relaxed")
    if i < count:
        row = tl.load(Active + i)
        history = tl.load(Lengths + row)
        old = history - RECENT
        old_blocks = tl.cdiv(old, BT)
        index = tl.arange(0, PAD)
        mean = tl.load(Means + row * NT + index, index < old_blocks, 0.)
        # Scores are nonnegative. IEEE bits order them monotonically; the
        # reversed block ID implements the reference stable descending sort.
        key = mean.to(tl.int32, bitcast=True).to(tl.int64) * PAD + (PAD - 1 - index)
        ids = PAD - 1 - (tl.sort(tl.where(index < old_blocks, key, -1), descending=True).to(tl.int32) & (PAD - 1))
        tail_rank = tl.min(tl.where(ids == old_blocks - 1, index, PAD), axis=0)
        tail_size = old - (old_blocks - 1) * BT
        output = tl.arange(0, REMOTE)
        # Exactly one physical block may be partial. Skip its missing
        # positions before filling the fixed token budget from lower ranks.
        rank_offset = output + tl.where(output >= tail_rank * BT + tail_size, BT - tail_size, 0)
        blocks = tl.gather(ids, rank_offset // BT, axis=0)
        picked = tl.sort(blocks * BT + rank_offset % BT, descending=False)
        tl.store(Selected + row * REMOTE + output, picked.to(tl.int64))
        due = tl.load(Due + row)
        tl.store(Due + row, due + ((history - due) // INTERVAL + 1) * INTERVAL)
        if row == tl.load(Last):
            tl.store(LastHistory, history)
            tl.store(LastIndices + output, picked.to(tl.int64))


class BatchRank:
    def __init__(self, selected, due, capacity):
        batch = selected.shape[0]
        assert selected.shape == (batch, 1, REMOTE) and selected.dtype == torch.long
        assert due.shape == (batch,) and due.dtype == torch.int32
        self.due = due.contiguous()
        self.selected = selected.contiguous()
        self.batch = batch
        self.tiles = triton.cdiv(capacity, RANK_BLOCK)
        self.capacity = self.tiles * RANK_BLOCK
        gpu = selected.device
        self.active = torch.empty(batch, device=gpu, dtype=torch.int32)
        self.count = torch.empty((), device=gpu, dtype=torch.int32)
        self.last = torch.empty_like(self.count)
        self.logits = torch.empty((batch, 16, self.capacity), device=gpu, dtype=torch.float32)
        self.lse = torch.empty((batch, 16, self.tiles), device=gpu, dtype=torch.float32)
        self.norm = torch.empty((batch, 16), device=gpu, dtype=torch.float32)
        self.means = torch.empty((batch, self.tiles), device=gpu, dtype=torch.float32)
        self.stats = torch.zeros(4, device=gpu, dtype=torch.int32)
        self.last_history = torch.zeros((), device=gpu, dtype=torch.int32)
        self.last_indices = torch.zeros(REMOTE, device=gpu, dtype=torch.long)

    def refresh(self, q, cache, table, lengths, scale):
        pages, page, heads, dk = cache.shape
        n, nt, bt = self.batch, self.tiles, RANK_BLOCK
        assert q.shape == (n, 16, 576) and q.dtype == cache.dtype == torch.bfloat16
        assert (heads, dk) == (1, 576) and lengths.shape == (n,) and lengths.is_contiguous()
        assert table.shape[0] == n and table.stride(1) == 1
        assert self.capacity - bt < table.shape[1] * page
        pad = triton.next_power_of_2(nt)
        programs = min(160, n * nt)
        _make_queue[(1,)](lengths, self.due, self.active, self.count, self.last,
                          n, triton.next_power_of_2(n), BUDGET, num_warps=4)
        _score_pages[(programs,)](q, cache, table, lengths, self.active, self.count, self.logits,
                                 self.lse, scale, *q.stride(), cache.stride(0), cache.stride(1), cache.stride(3),
                                 table.stride(0), pages, page, self.capacity, nt, bt, dk, 64, programs,
                                 num_warps=4, num_stages=1)
        _head_norm[(n,)](lengths, self.active, self.count, self.lse, self.norm, nt, bt, pad, num_warps=4)
        _block_mass[(programs,)](lengths, self.active, self.count, self.logits, self.norm, self.means,
                                 self.capacity, nt, bt, RECENT, programs, num_warps=4)
        _select[(n,)](lengths, self.due, self.active, self.count, self.last, self.means,
                      self.selected, self.stats, self.last_history, self.last_indices,
                      nt, pad, bt, RECENT, REMOTE, REFRESH_INTERVAL, num_warps=4)
