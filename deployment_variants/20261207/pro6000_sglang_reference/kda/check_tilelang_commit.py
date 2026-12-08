"""Check a two-request TileLang staged verify, including a rejected W16 write."""
from argparse import ArgumentParser
import json
from pathlib import Path

import torch

from state_adapter import DEPTH, HEADS, Layer, Store


def sample(rows):
    def bf16(*shape):
        return torch.randn(shape, device="cuda", dtype=torch.bfloat16) * .5

    return dict(mixed_qkv=bf16(rows, 3 * HEADS * 128), a=bf16(rows, HEADS * 128), b=bf16(rows, HEADS),
                A_log=torch.linspace(-4, 1, HEADS, device="cuda"),
                dt_bias=torch.randn(HEADS, 128, device="cuda"), scale=128 ** -.5, lower_bound=None)


def select_input(inputs, row):
    return dict(inputs, **{k:inputs[k][row:row+1] for k in ("mixed_qkv", "a", "b")})


def main():
    parser = ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.manual_seed(20322)
    torch.cuda.manual_seed_all(20322)
    assert torch.cuda.get_device_capability() == (12, 0) and torch.cuda.device_count() == 1
    slots = torch.tensor([5, 2], device="cuda", dtype=torch.int32)
    one = torch.tensor([0], device="cuda", dtype=torch.int32)
    layer = Layer(8, 2, True)
    layer.live.pack(torch.randn(2, HEADS, 128, 128, device="cuda") * .032, slots)
    for _ in range(13):
        layer.live.step(sample(2), slots)
    layer.live.step(sample(1), slots[1:2])
    assert layer.live.clock[slots].tolist() == [13, 14]
    candidates = [sample(2) for _ in range(DEPTH)]
    for step in candidates:
        step.update(A_log=candidates[0]["A_log"], dt_bias=candidates[0]["dt_bias"])
    parts = [step["mixed_qkv"].view(2, 3, HEADS, 128) for step in candidates]
    qkv = [torch.stack([step[:, i] for step in parts], dim=1).reshape(1, 2 * DEPTH, HEADS, 128)
           for i in range(3)]
    attrs = dict(q=qkv[0], k=qkv[1], v=qkv[2], cache_indices=slots,
                 a=torch.stack([s["a"] for s in candidates], dim=1),
                 b=torch.stack([s["b"] for s in candidates], dim=1),
                 A_log=candidates[0]["A_log"], dt_bias=candidates[0]["dt_bias"], lower_bound=None)
    chosen = torch.tensor([1, 3], device="cuda", dtype=torch.int32)
    snapshots = Store(8, HEADS)
    snapshots.copy_from(layer.live, slots, slots)
    expected = torch.empty(2, DEPTH, HEADS, 128, device="cuda", dtype=torch.bfloat16)
    references = [Store(1, HEADS), Store(1, HEADS)]
    for row, reference in enumerate(references):
        reference.copy_from(layer.live, one, slots[row:row+1])
        for index, step in enumerate(candidates):
            expected[row, index] = reference.step(select_input(step, row), one)[0, 0]
            if index == (1, 3)[row]:
                snapshots.copy_from(reference, slots[row:row+1], one)
    expected = expected.view_as(layer.verify(attrs))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = layer.verify(attrs)
        layer.commit(slots, chosen)
    graph.replay()
    assert torch.isfinite(actual).all().item() and torch.equal(actual, expected)
    clocks = layer.live.clock[slots].tolist()
    assert clocks == [15, 18]
    for field in layer.live.field_names:
        assert torch.equal(getattr(layer.live,field)[slots],getattr(snapshots,field)[slots]),field
    args.output.write_text(json.dumps(dict(mode="tilelang", full_verify_positions=DEPTH, requests=2,
        graph_replays=1, selected_steps=chosen.tolist(), clocks_initial=[13,14], clocks_committed=clocks,
        only_second_request_writes_checkpoint=True, outputs_equal=True, all_persistent_fields_equal=True), indent=2)+"\n")
    print("PASS TileLang two-request four-position verify; only the accepted W16 write persisted.", flush=True)


if __name__ == "__main__":
    main()
