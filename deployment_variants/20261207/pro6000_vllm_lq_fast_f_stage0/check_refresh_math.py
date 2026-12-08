"""CPU-only comparison of one paged-K scan against the original RIFT rank.

The one-pass formula retains a causal log-sum-exp for each observation and
query head in each 128-token block. A block straddling the recent cutoff has
separate full-history and remote-only partials, computed from the same Q·K.
The full-history denominator is reconstructed before scoring the old blocks.
"""

import argparse
import json
from pathlib import Path
import sys
from unittest.mock import patch

import torch


BASELINE = Path(__file__).resolve().parent.parent / "pro6000_vllm_lq"
sys.path.insert(0, str(BASELINE))
import rift_indices as legacy


def block_sizes(positions):
    starts = torch.arange(0, positions, legacy.RANK_BLOCK)
    return (positions - starts).clamp(max=legacy.RANK_BLOCK)


def choose_positions(scores, old):
    """Use stable block order, then fill the remainder from the next block."""
    order = scores.argsort(dim=-1, descending=True, stable=True)
    take = legacy.REMOTE // legacy.RANK_BLOCK + 2
    offsets = torch.arange(legacy.RANK_BLOCK)
    packed = (order[:, :take, None] * legacy.RANK_BLOCK + offsets).flatten(1)
    valid_first = (packed >= old).long().argsort(dim=-1, stable=True)
    return packed.gather(1, valid_first[:, :legacy.REMOTE]).sort(-1).values


def near_cutoff(scores, old):
    """Allow an exact token-score replay when the floating-point cutoff is ambiguous."""
    order = scores.argsort(dim=-1, descending=True, stable=True)
    sizes = block_sizes(old)[order]
    cutoff = (sizes.cumsum(-1) < legacy.REMOTE).sum(-1, keepdim=True)
    ordered = scores.gather(1, order)
    center = ordered.gather(1, cutoff)
    ranks = torch.arange(ordered.shape[-1])
    neighbors = (ranks - cutoff).abs() == 1
    threshold = 8 * torch.finfo(scores.dtype).eps * ordered.abs().amax(-1, keepdim=True)
    return (((ordered - center).abs() <= threshold) & neighbors).any(-1)


def token_score_replay(logits, old, group, tile=4096):
    """Use the legacy token-score reductions from resident logits, without reading K."""
    normalizer = torch.full_like(logits[..., 0], -torch.inf)
    for piece in logits.split(tile, dim=-1):
        normalizer = normalizer.logaddexp(piece.logsumexp(-1))
    return (logits[..., :old] - normalizer.unsqueeze(-1)).exp().sum((1, 2)) / group


def one_scan(query, positions, cache, page_table, history, scale):
    observations, query_heads, width = query.shape
    _, page_size, key_heads, _ = cache.shape
    group = query_heads // key_heads
    queries = query.float().reshape(observations, key_heads, group, width).permute(1, 0, 2, 3)
    old = history - legacy.RECENT
    full_partial, old_partial, cached_logits = [], [], []

    for start in range(0, history, legacy.RANK_BLOCK):
        stop = min(start + legacy.RANK_BLOCK, history)
        index = torch.arange(start, stop)
        slots = page_table[index // page_size]
        # This is the only load from target K for each logical position.
        keys = cache[slots, index % page_size].float()
        logits = torch.einsum("hagd,thd->hagt", queries, keys) * scale
        causal = index > positions[:, None]
        logits = logits.masked_fill(causal[None, :, None, :], -torch.inf)
        cached_logits.append(logits)
        full_partial.append(logits.logsumexp(-1))
        remote_count = min(stop, old) - start
        if remote_count > 0:
            if remote_count == stop - start:
                old_partial.append(full_partial[-1])
            else:
                old_partial.append(logits[..., :remote_count].logsumexp(-1))

    normalizer = torch.stack(full_partial, -1).logsumexp(-1)
    assert torch.isfinite(normalizer).all()
    # Mean per block before merging observations/heads. Each query head has
    # its own normalizer. The legacy divides by group, not observations.
    old_log_mean = torch.stack(old_partial, -1) - block_sizes(old).float().log()
    scores = (old_log_mean - normalizer.unsqueeze(-1)).exp().sum((1, 2)) / group
    selected = choose_positions(scores, old)
    replayed = near_cutoff(scores, old)
    compatible = selected.clone()
    if replayed.any():
        # Keep only the ambiguous heads in the replay. The cached Q·K outputs
        # are reused as FP32 numbers, with no additional target-cache access.
        logits = torch.cat([piece[replayed] for piece in cached_logits], dim=-1)
        compatible[replayed] = legacy.top_remote_blocks(token_score_replay(logits, old, group))
    return scores, selected, compatible, replayed


def original(query, positions, cache, page_table, history, scale):
    """Capture the original scores at the real legacy block ranking boundary."""
    original_top = legacy.top_remote_blocks
    block_scores = []

    def capture(token_scores):
        sizes = block_sizes(token_scores.shape[-1])
        pad = sizes.numel() * legacy.RANK_BLOCK - token_scores.shape[-1]
        padded = torch.nn.functional.pad(token_scores, (0, pad))
        blocks = padded.view(token_scores.shape[0], -1, legacy.RANK_BLOCK)
        block_scores.append(blocks.sum(-1) / sizes)
        return original_top(token_scores)

    with patch.object(legacy, "top_remote_blocks", capture):
        selected = legacy.rank_remote(query, positions, cache, page_table, history, scale)
    assert len(block_scores) == 1
    return block_scores[0], selected


def make_fixture(history, page_size, heads, observers, mode, seed):
    head_width, query_heads = 24, 16
    rng = torch.Generator(device="cpu").manual_seed(seed)
    blocks = (history + page_size - 1) // page_size
    pages = torch.randperm(blocks + 5, generator=rng)[:blocks]
    cache = torch.randn((blocks + 5, page_size, heads, head_width), generator=rng).bfloat16()
    query = torch.randn((observers, query_heads, head_width), generator=rng).bfloat16()
    old = history - legacy.RECENT
    if mode == "causal_old_tail":
        positions = torch.arange(old - observers // 2, old + observers // 2)
    else:
        positions = torch.arange(history - observers, history)
    if mode in ("tied", "tail_boost"):
        cache.zero_()
        query.zero_()
    if mode == "tail_boost":
        query[..., 0] = 1
        tail = torch.arange((old // legacy.RANK_BLOCK) * legacy.RANK_BLOCK, old)
        cache[pages[tail // page_size], tail % page_size, :, 0] = 12
    return query, positions, cache, pages, history, head_width ** -0.5


CASES = (
    ("gdn_one_target_query", 4207, 544, 4, 1, "random"),
    ("kda_one_target_query", 8309, 1024, 1, 1, "random"),
    ("gdn_initial_64_queries", 2305, 544, 4, 64, "random"),
    ("kda_causal_old_tail", 2581, 1024, 1, 64, "causal_old_tail"),
    ("exact_equal_block_scores", 4096, 544, 4, 1, "tied"),
    ("equal_blocks_with_short_tail", 2185, 544, 4, 1, "tied"),
    ("high_scoring_short_tail", 2185, 544, 4, 1, "tail_boost"),
)


@torch.inference_mode()
def check():
    torch.set_num_threads(2)
    output = []
    for seed, (name, history, page_size, heads, observers, mode) in enumerate(CASES, start=1):
        inputs = make_fixture(history, page_size, heads, observers, mode, seed)
        reference, previous = original(*inputs)
        candidate, chosen, compatible, replayed = one_scan(*inputs)
        torch.testing.assert_close(candidate, reference, atol=2e-7, rtol=4e-6)
        assert chosen.shape == previous.shape == (heads, legacy.REMOTE)
        assert ((chosen[:, 1:] - chosen[:, :-1]) > 0).all()
        old = history - legacy.RECENT
        assert chosen.min() >= 0 and chosen.max() < old
        if mode == "tied" and old % legacy.RANK_BLOCK == 0:
            assert torch.equal(chosen, torch.arange(legacy.REMOTE).expand_as(chosen))
        if mode == "tail_boost":
            tail = torch.arange(old - old % legacy.RANK_BLOCK, old)
            assert torch.equal(chosen[:, -len(tail):], tail.expand(heads, -1))
        # A different FP32 reduction can turn an exact mathematical tie into
        # a one-ULP ordering change. Distinguish this from a ranked-score error.
        equal = torch.equal(chosen, previous)
        if mode == "random" or mode == "causal_old_tail":
            assert equal, f"Non-tie selection mismatch in {name}"
        assert torch.equal(compatible, previous), f"Cached token-score tie replay mismatch in {name}"
        common = (chosen[..., None] == previous[:, None, :]).any(-1).sum(-1)
        adopted = torch.zeros((heads, old), dtype=torch.bool).scatter_(1, chosen, True)
        original_mask = torch.zeros((heads, old), dtype=torch.bool).scatter_(1, previous, True)
        if not equal:
            changed_block = ((adopted ^ original_mask).nonzero()[:, 1] // legacy.RANK_BLOCK).unique()
            span = candidate[:, changed_block].amax(-1) - candidate[:, changed_block].amin(-1)
            assert span.max().item() <= 2e-7
        output.append(dict(fixture=name, history=history, old_positions=old, old_tail=old % legacy.RANK_BLOCK,
                           page_size=page_size, kv_heads=heads, observations=observers,
                           maximum_score_difference=(candidate - reference).abs().max().item(),
                           exact_selected_indices=equal, common_selected_positions_per_head=common.tolist(),
                           tie_replayed_kv_heads=replayed.nonzero().flatten().tolist(),
                           exact_selected_indices_with_tie_replay=True,
                           cached_fp32_logit_bytes=4 * observers * inputs[0].shape[1] * history,
                           reference_paged_key_head_positions=heads * (history + old),
                           one_scan_paged_key_head_positions=heads * history))
    return dict(device="cpu", torch=torch.__version__, score_tolerance=dict(atol=2e-7, rtol=4e-6),
                fixtures=output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    text = json.dumps(check(), indent=2) + "\n"
    if args.out is not None:
        args.out.write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
