"""Check the GDN stage-zero Triton path against deployed and FP32 references."""

from argparse import ArgumentParser
import json
from pathlib import Path

import torch

from grouped_draft_attention import indexed_attention as deployed_attention
from grouped_stage0 import indexed_attention as stage0_attention


OUTPUT_TOLERANCE = dict(atol=0.002, rtol=0.02)
LSE_TOLERANCE = dict(atol=0.001, rtol=0.001)


def inputs(batch):
    device = "cuda"
    pages_per_request, page_size, dim, kv_heads = 272, 16, 256, 4
    pages = batch * pages_per_request
    # The deployed cache is [page, KV head, token, K+V] before this strided view.
    storage = torch.randn((pages, kv_heads, page_size, 2 * dim), device=device,
                          dtype=torch.bfloat16)
    keys, values = storage.transpose(1, 2).split(dim, dim=-1)
    requests = torch.arange(batch, device=device, dtype=torch.int32)
    head = torch.arange(kv_heads, device=device, dtype=torch.int32)
    positions = torch.arange(1024, device=device, dtype=torch.int32)
    end = 8192 + (requests * 3) % 7
    old = 128 + 64 * head[None, :, None] + positions[None, None, :]
    recent = end[:, None, None] - 1024 + positions[None, None, :]
    suffix = end[:, None, None] + torch.arange(4, device=device, dtype=torch.int32)
    logical = torch.cat((old.expand(batch, -1, -1), recent.expand(-1, kv_heads, -1),
                         suffix.expand(-1, kv_heads, -1)), dim=-1)
    logical[-1].fill_(-1)
    logical[-1, :, :306] = torch.arange(306, device=device, dtype=torch.int32)

    # Only selected 8K logical pages need backing in this fixture. Remote
    # and recent pages fall in disjoint ranges after this modulo mapping.
    table = torch.randperm(pages, device=device, dtype=torch.int32).view(batch, pages_per_request)
    safe = logical.clamp_min(0)
    page = table[requests[:, None, None].long(), (safe // page_size % pages_per_request).long()]
    physical = (page * page_size + safe % page_size).masked_fill(logical < 0, -1)
    physical[0, 1, 17] = pages * page_size
    physical[-1, 2, 34] = -1

    query_positions = end[:, None] + torch.tensor([-2, -1, 0, 2], device=device, dtype=torch.int32)
    query_positions[-1] = torch.tensor([303, 304, 305, -1], device=device, dtype=torch.int32)
    query_positions[0, 0] = 0  # A valid request for which every selected slot is future.
    query_requests = requests.repeat_interleave(4)
    query_requests[-2] = -1  # A masked row even though its absolute position exists.
    query = torch.randn((batch * 4, 16, dim), device=device, dtype=torch.bfloat16)
    return query, keys, values, logical, physical, query_positions.flatten(), query_requests, dim**-0.5


def fp32_reference(data, request_ids):
    query, keys, values, logical, physical, positions, requests, scale = data
    pages, page_size = keys.shape[:2]
    rows = torch.tensor([req * 4 + c for req in request_ids for c in range(4)], device=query.device)
    expected = torch.zeros((rows.numel(), 16, 256), device=query.device, dtype=torch.float32)
    lse = torch.full(expected.shape[:2], -float("inf"), device=query.device, dtype=torch.float32)
    for i, (req, pos) in enumerate(zip(requests[rows].tolist(), positions[rows].tolist())):
        if req < 0 or pos < 0:
            continue
        for head in range(4):
            where, slots = logical[req, head], physical[req, head]
            mask = (where >= 0) & (where <= pos) & (slots >= 0) & (slots < pages * page_size)
            selected = slots[mask].long()
            if not selected.numel():
                continue
            k = keys[selected // page_size, selected % page_size, head].float()
            v = values[selected // page_size, selected % page_size, head].float()
            q_heads = slice(head * 4, (head + 1) * 4)
            scores = (query[rows[i], q_heads].float() @ k.T) * scale
            expected[i, q_heads] = scores.softmax(-1) @ v
            lse[i, q_heads] = scores.logsumexp(-1)
    return rows, expected, lse


def compare(actual, expected):
    value, lse = actual
    expected_value, expected_lse = expected
    torch.testing.assert_close(value.float(), expected_value.float(), **OUTPUT_TOLERANCE)
    torch.testing.assert_close(lse, expected_lse, **LSE_TOLERANCE)
    finite = torch.isfinite(expected_lse)
    assert torch.equal(torch.isfinite(lse), finite)
    assert torch.isneginf(lse[~finite]).all() and not value[~finite].count_nonzero()
    return dict(out_max_abs=(value.float() - expected_value.float()).abs().max().item(),
                lse_max_abs=(lse[finite] - expected_lse[finite]).abs().max().item(),
                exact_out_elements=int((value == expected_value.to(value.dtype)).sum()),
                out_elements=value.numel(), masked_heads=int((~finite).sum()))


@torch.inference_mode()
def qualify(batch):
    data = inputs(batch)
    _, keys, _, _, physical, positions, _, _ = data
    eager = stage0_attention(*data)
    deployed = deployed_attention(*data)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graphed = stage0_attention(*data)
    graph.replay()
    for result, reference in zip(graphed, eager):
        torch.testing.assert_close(result, reference, atol=0, rtol=0)

    oracle_requests = sorted({0, batch // 2, batch - 1})
    rows, value, lse = fp32_reference(data, oracle_requests)
    result = {"initial": {"deployed": compare(graphed, deployed),
                           "fp32": compare((graphed[0][rows], graphed[1][rows]), (value, lse))}}
    for mutation in ("absolute_positions", "physical_slots"):
        previous = graphed[0].clone()
        if mutation == "absolute_positions":
            positions[1::4].sub_(65)
            positions[3:-4:4].add_(2)
        else:
            pages, page_size = keys.shape[:2]
            valid = (physical >= 0) & (physical < pages * page_size)
            mapped = ((physical // page_size + 7) % pages) * page_size + physical % page_size
            physical.copy_(torch.where(valid, mapped, physical))
        graph.replay()
        assert not torch.equal(previous, graphed[0]), f"{mutation} did not affect captured output"
        rows, value, lse = fp32_reference(data, oracle_requests)
        result[mutation] = {
            "deployed": compare(graphed, deployed_attention(*data)),
            "fp32": compare((graphed[0][rows], graphed[1][rows]), (value, lse)),
        }
    return dict(batch=batch, query_shape=list(data[0].shape), cache_strides=list(keys.stride()),
                logical_shape=list(data[3].shape), oracle_requests=oracle_requests,
                graph_replays=3, comparisons=result)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--batches", nargs="+", type=int, choices=(2, 32), default=(2, 32))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (12, 0)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(17)
    receipt = dict(gpu=torch.cuda.get_device_name(), uuid=str(torch.cuda.get_device_properties(0).uuid),
                   output_tolerance=OUTPUT_TOLERANCE, lse_tolerance=LSE_TOLERANCE,
                   probability_residual=False, results=[qualify(batch) for batch in args.batches])
    payload = json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.out:
        with args.out.open("x") as fd:
            fd.write(payload)
    print(payload, end="")
