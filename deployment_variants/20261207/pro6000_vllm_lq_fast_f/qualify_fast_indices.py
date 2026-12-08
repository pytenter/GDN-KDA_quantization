"""Compare replayed fused draft indices with the original paged RIFT mapping."""

import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import torch

sys.path.insert(1, str(Path(__file__).resolve().parent.parent / "pro6000_vllm_lq"))
from fast_rift import DraftBuffers, STAGES, VERIFY_WIDTH
from rift_indices import BUDGET, REMOTE, paged_slots, visible_positions


def frame(rows, heads, cols, variant):
    """Generate non-contiguous reordered page tables and independent head selections."""
    ids, values = zip(*rows)
    device = "cuda"
    lengths = torch.tensor(values, device=device, dtype=torch.int32)
    pages = torch.arange(1, 2 * len(rows) * cols + 1, device=device, dtype=torch.int32)
    table = pages.roll(7 * variant).reshape(len(rows), -1).flip(1)[:, ::2]
    offsets = torch.arange(REMOTE, device=device)
    selected = {}
    for i, (request, length) in enumerate(rows):
        spread = max(0, length - BUDGET)
        choices = []
        for head in range(heads):
            stride = ((head + 1) * (i + variant + 1) * 128) % (spread + 1)
            choice = offsets + stride
            if spread and variant % 2:
                # Exercise a partial recent-side block appended to old positions.
                choice = torch.cat((choice[:-1], choice.new_tensor([length - REMOTE - 1])))
            choices.append(choice)
        selected[request] = torch.stack(choices)
    return ids, lengths, table, selected


@torch.inference_mode()
def qualify(heads, page_size):
    rows = 3
    cols = 24
    keys = torch.empty((1, page_size, heads, 1), device="cuda", dtype=torch.bfloat16)
    scenarios = [
        (("a", 2047), ("b", 2048), ("c", 2049)),
        (("b", 4096), ("c", 4103), ("a", 2048)),
        (("c", 8192), ("a", 8193), ("b", 8197)),
        (("reused", 8192), ("b", 8193), ("c", 8197)),
    ]
    tests = [frame(requests, heads, cols, i) for i, requests in enumerate(scenarios)]
    ids, lengths, table, selected = tests[0]
    buffers = DraftBuffers(rows, heads, table, lengths)
    buffers.update(SimpleNamespace(block_table_tensor=table), lengths, selected, ids)

    # First call compiles Triton outside capture, then each graph replays the
    # actual fused launch against the same buffers with changed contents.
    graphs = []
    for step in range(STAGES):
        buffers.indices(keys, step)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            logical, physical, queries = buffers.indices(keys, step)
        graphs.append((graph, logical, physical, queries))

    receipts = []
    for i, (ids, lengths, table, selected) in enumerate(tests):
        buffers.update(SimpleNamespace(block_table_tensor=table), lengths, selected, ids)
        old = torch.stack(tuple(selected[request] for request in ids))
        entry = dict(requests=ids, accepted=lengths.tolist(), stages=[])
        for step, (graph, logical, physical, queries) in enumerate(graphs):
            graph.replay()
            ref = visible_positions(lengths, lengths + step, old)
            slots = paged_slots(table, ref, page_size)
            torch.testing.assert_close(logical.long(), ref, rtol=0, atol=0)
            torch.testing.assert_close(physical.long(), slots, rtol=0, atol=0)
            query_count = VERIFY_WIDTH if step == 0 else 1
            expected_rows = torch.arange(rows, device="cuda", dtype=queries.dtype)
            torch.testing.assert_close(queries, expected_rows.repeat_interleave(query_count), rtol=0, atol=0)
            entry["stages"].append(dict(step=step, queries=queries.numel(),
                                        indexed=(logical >= 0).sum(-1).tolist(), graph_replay=True))
        receipts.append(entry)
    return dict(heads=heads, page_size=page_size, frames=receipts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = dict(gdn=qualify(4, 544), kda=qualify(1, 1024))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
