"""Qualify the grouped Qwen/Ling indexed kernel on the benchmark device."""

from argparse import ArgumentParser
import json

import torch

from grouped_draft_attention import indexed_attention


def inputs(model, packed, *, all_long=False):
    options = dict(device="cuda", dtype=torch.bfloat16)
    page_size, pages_per_request, heads = 16, 272, 16
    request_count = 32 if all_long else 2
    pages = pages_per_request * request_count
    if model == "gdn":
        kv_heads, dim, vdim = 4, 256, 256
        cache = torch.randn((pages, kv_heads, page_size, dim + vdim), **options)
        keys, values = cache.transpose(1, 2).split((dim, vdim), dim=-1)
    else:
        kv_heads, dim, vdim = 1, 576, 512
        keys = torch.randn((pages, page_size, dim), **options).unsqueeze(2)
        values = keys[..., :vdim]
    position = torch.arange(1024, device="cuda", dtype=torch.long)
    old = position[None, :] + 128 * torch.arange(kv_heads, device="cuda")[:, None]
    recent = 3088 + position.expand(kv_heads, -1)
    private = torch.arange(4112, 4116, device="cuda").expand(kv_heads, -1)
    long_history = torch.cat((old, recent, private), dim=-1)
    short_history = torch.full_like(long_history, -1)
    short_history[:, :1014] = torch.arange(1014, device="cuda")
    if all_long:
        logical = long_history.expand(request_count, -1, -1).contiguous()
        queries_per_request = packed // request_count
        assert queries_per_request * request_count == packed
        query_indices = torch.arange(packed, device="cuda")
        positions = 4112 + query_indices % queries_per_request
        requests = query_indices // queries_per_request
    else:
        logical = torch.stack((long_history, short_history))
        positions = torch.tensor([4112, 4113, 1011, 1012, -1, -1], device="cuda")
        requests = torch.tensor([0, 0, 1, 1, 0, -1], device="cuda")
        rows = torch.arange(packed, device="cuda") % positions.numel()
        positions, requests = positions[rows], requests[rows]
    table = torch.randperm(pages, device="cuda").reshape(request_count, pages_per_request)
    request_index = torch.arange(request_count, device="cuda")[:, None, None]
    slots = table[request_index, logical.clamp_min(0) // page_size] * page_size
    slots = (slots + logical.clamp_min(0) % page_size).masked_fill(logical < 0, -1)
    query = torch.randn((packed, heads, dim), **options)
    return query, keys, values, logical, slots, positions, requests, dim ** -0.5


def reference(data):
    query, keys, values, logical, slots, positions, requests, scale = data
    group = query.shape[1] // keys.shape[2]
    result = query.new_zeros((*query.shape[:2], values.shape[-1]), dtype=torch.float32)
    lse = query.new_full(query.shape[:2], -float("inf"), dtype=torch.float32)
    page_size = keys.shape[1]
    for row, (position, request) in enumerate(zip(positions.tolist(), requests.tolist())):
        if position < 0 or request < 0:
            continue
        for kh in range(keys.shape[2]):
            valid = (logical[request, kh] >= 0) & (logical[request, kh] <= position)
            address = slots[request, kh, valid]
            k = keys[address // page_size, address % page_size, kh].float()
            v = values[address // page_size, address % page_size, kh].float()
            heads = slice(kh * group, (kh + 1) * group)
            score = (query[row, heads].float() @ k.T) * scale
            result[row, heads] = score.softmax(-1) @ v
            lse[row, heads] = score.logsumexp(-1)
    return result, lse


def capture(fn, data):
    result = fn(*data)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graphed = fn(*data)
    graph.replay()
    for actual, expected in zip(graphed, result):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    return graph, graphed


def qualify(model):
    data = inputs(model, 6)
    expected, expected_lse = reference(data)
    values, lse = indexed_attention(*data)
    precise, precise_lse = indexed_attention(*data, compensate=True)
    torch.testing.assert_close(values, expected.to(values.dtype), atol=0.002, rtol=0.02)
    torch.testing.assert_close(precise, expected.to(values.dtype), atol=0.001, rtol=0.01)
    torch.testing.assert_close(lse, expected_lse, atol=0.001, rtol=0.001)
    torch.testing.assert_close(precise_lse, lse, atol=1e-6, rtol=1e-6)
    graph, replay = capture(indexed_attention, data)
    # The same graph must remask after the caller changes the absolute position.
    data[-3][0] -= 16
    graph.replay()
    expected_after, expected_lse_after = reference(data)
    torch.testing.assert_close(replay[0], expected_after.to(values.dtype), atol=0.002, rtol=0.02)
    torch.testing.assert_close(replay[1], expected_lse_after, atol=0.001, rtol=0.001)
    return dict(max_output_error=(values.float() - expected).abs().max().item(),
                max_compensated_error=(precise.float() - expected).abs().max().item(),
                max_lse_error=(lse[:4] - expected_lse[:4]).abs().max().item(),
                shape=list(values.shape), replay_remasked=True)


def elapsed(graph, calls):
    before = torch.cuda.Event(enable_timing=True)
    after = torch.cuda.Event(enable_timing=True)
    before.record()
    for _ in range(calls):
        graph.replay()
    after.record()
    after.synchronize()
    return before.elapsed_time(after) / calls


def benchmark(model, calls):
    from rift_indexed_attention import indexed_attention as scalar_attention

    results = {}
    for packed in (32, 128):
        data = inputs(model, packed, all_long=True)
        graphs = {key: capture(fn, data)[0] for key, fn in
                  (("old", scalar_attention), ("grouped", indexed_attention))}
        measures = {key: [] for key in graphs}
        for repeat in range(3):
            order = ("old", "grouped") if repeat % 2 == 0 else ("grouped", "old")
            for key in order:
                measures[key].append(elapsed(graphs[key], calls))
        results[packed] = measures
    return results


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--benchmark-calls", type=int, default=0)
    parser.add_argument("--model", choices=("gdn", "kda", "both"), default="both")
    args = parser.parse_args()
    torch.manual_seed(17)
    models = ("gdn", "kda") if args.model == "both" else (args.model,)
    result = {model: qualify(model) for model in models}
    if args.benchmark_calls:
        result["graph_milliseconds_per_call"] = {
            model: benchmark(model, args.benchmark_calls) for model in models
        }
    print(json.dumps(result, indent=2, sort_keys=True))
