"""CPU RIFT indexing qualification and optional GPU attention comparison."""

from argparse import ArgumentParser
import json

import torch

from rift_indices import (
    accepted_target_rows,
    next_refresh_length,
    paged_slots,
    rank_remote,
    top_remote_blocks,
    visible_positions,
)


def check_indices():
    torch.set_num_threads(2)
    torch.manual_seed(17)
    query = torch.arange(8).reshape(8, 1, 1)
    pos = torch.tensor([4096, 4097, 4098, 4099, 800, 801, 802, 803])
    query, selected, lengths = accepted_target_rows(
        query, pos, torch.tensor([3, 5]), torch.tensor([0, 4, 8]),
        torch.tensor([4100, 804]), torch.tensor([0, 2]),
    )
    assert query.flatten().tolist() == [3, 5]
    assert selected.tolist() == [4099, 801] and lengths.tolist() == [4100, 802]

    # Select the incomplete old tail when it has larger mean importance.
    old = 2048 + 61
    score = torch.zeros((2, old))
    score[0, -61:] = 10
    score[0, 128:256] = 3
    score[1, 1792:1920] = 7
    remote = top_remote_blocks(score)
    for head in range(2):
        blocks = [list(range(i, min(i + 128, old))) for i in range(0, old, 128)]
        blocks.sort(key=lambda block: float(score[head, block].mean()), reverse=True)
        assert remote[head].tolist() == sorted(x for x in
                                               [k for block in blocks for k in block][:1024])

    history, page_size = 4109, 16
    pages = torch.randperm(300)
    cache = torch.randn(300, page_size, 2, 4)
    guide = torch.randn(64, 4, 4)
    query_positions = torch.arange(history - 64, history)
    indices = rank_remote(guide, query_positions, cache, pages, history, scale=0.51, tile=513)
    logical = torch.arange(history)
    dense = cache[pages[logical // page_size], logical % page_size]
    mass = torch.einsum("qhd,khd->qhk", guide, dense.repeat_interleave(2, dim=1)) * 0.51
    mass.masked_fill_((logical[None, :] > query_positions[:, None])[:, None, :], -torch.inf)
    mass = mass.softmax(-1).view(64, 2, 2, history).sum((0, 2)) / 2
    assert torch.equal(indices, top_remote_blocks(mass[:, : history - 1024]))

    logical = visible_positions(torch.tensor([history, 1023]), torch.tensor([history + 2, 1024]),
                                torch.stack((indices, indices)))
    slots = paged_slots(pages.repeat(2, 1), logical, page_size)
    assert logical.shape == slots.shape == (2, 2, 2052)
    for head in range(2):
        tokens = logical[0, head, :2050]
        assert tokens.unique().numel() == 2050
        assert torch.equal(tokens[1024:], torch.arange(history - 1024, history + 2))
        assert torch.equal(logical[1, head, :1024], torch.arange(1024))
        assert (logical[1, head, 1024:] == -1).all()
        assert torch.equal(slots[0, head, :2050], pages[tokens // 16] * 16 + tokens % 16)
    assert next_refresh_length(4096) == 4224 and next_refresh_length(4227, 4224) == 4352
    return dict(accepted_rows=True, causal_rank=True, ragged_block=True,
                unique_budget=True, absolute_pages=True, refresh_stride=True)


def check_attention():
    from rift_indexed_attention import indexed_attention

    torch.manual_seed(17)
    device = torch.device("cuda")
    opts = dict(dtype=torch.bfloat16, device=device)
    results = {}
    for model, heads, dim, vdim in (("gdn", 4, 256, 256), ("kda", 1, 576, 512)):
        query = torch.randn(4, 16, dim, **opts)
        keys = torch.randn(300, 16, heads, dim, **opts)
        values = keys[..., :vdim] if model == "kda" else torch.randn(300, 16, heads, vdim, **opts)
        table = torch.randperm(300, device=device).repeat(2, 1)
        history = torch.tensor([4112, 1012], device=device)
        page_size = keys.shape[1]
        remote = torch.arange(1024, device=device)[None, None, :].expand(2, heads, -1)
        logical = visible_positions(history, history + 2, remote)
        slots = paged_slots(table, logical, page_size)
        pos = torch.tensor([4112, 4113, 1012, -1], device=device)
        rows = torch.tensor([0, 0, 1, -1], device=device)
        scale = dim**-0.5
        actual, lse = indexed_attention(query, keys, values, logical, slots, pos, rows, scale)
        reference = torch.zeros_like(actual, dtype=torch.float32)
        ref_lse = torch.full_like(lse, -torch.inf)
        for q, row in enumerate((0, 0, 1)):
            for head in range(16):
                kh = head // (16 // heads)
                valid = (logical[row, kh] >= 0) & (logical[row, kh] <= pos[q])
                address = slots[row, kh, valid]
                k = keys[address // page_size, address % page_size, kh].float()
                v = values[address // page_size, address % page_size, kh].float()
                score = (k @ query[q, head].float()) * scale
                reference[q, head] = score.softmax(-1) @ v
                ref_lse[q, head] = score.logsumexp(-1)
        torch.testing.assert_close(actual, reference.to(actual.dtype), atol=0.002, rtol=0.02)
        torch.testing.assert_close(lse, ref_lse, atol=0.001, rtol=0.001)
        results[model] = dict(max_output_error=(actual.float() - reference).abs().max().item(),
                              max_lse_error=(lse[:3] - ref_lse[:3]).abs().max().item())
    return results


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    checks = dict(cpu=check_indices())
    if args.cuda:
        checks["cuda"] = check_attention()
    print(json.dumps(checks, indent=2, sort_keys=True))
