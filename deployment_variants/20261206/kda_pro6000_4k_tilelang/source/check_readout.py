"""Numerical comparison and diagnostic CUDA Graph timing for the slot kernels."""
from argparse import ArgumentParser
from collections import Counter
import json
import math
from pathlib import Path
from statistics import median
import traceback

import torch

from kda_slots import KdaStore
from kda_slots_base import KdaStore as DenseStore


HEADS = 16
K = 128


def sample(rows, gate, loga, bias, query_heads=HEADS):
    def noise(*shape):
        return torch.randn(shape, dtype=torch.bfloat16, device="cuda")

    return dict(mixed_qkv=noise(rows, (2 * query_heads + HEADS) * K) * .25,
                a=noise(rows, HEADS * K), b=noise(rows, HEADS), A_log=loga, dt_bias=bias,
                scale=K ** -.5, lower_bound=gate)


def error(x, y):
    x, y = x.float(), y.float()
    return ((x - y).norm() / y.norm().clamp_min(1.e-12)).item(), (x - y).abs().amax().item()


def reconstructed(store, slots):
    codes, sk, sv, u, q = (entry[slots].float() for entry in store.packed())
    return (codes / 127.) * sk[..., None, :] * sv[..., :, None] + q.transpose(-2, -1) @ u


def qualify(mode, gate):
    torch.manual_seed(16517)
    torch.cuda.manual_seed_all(16517)
    live = torch.tensor([5, 2], device="cuda", dtype=torch.int32)
    padded = torch.tensor([5, -1], device="cuda", dtype=torch.int32)
    initial = torch.randn(2, HEADS, K, K, device="cuda") * .03125
    loga = torch.linspace(-5, 1, HEADS, device="cuda")
    bias = torch.randn(HEADS, K, device="cuda")
    base, trial, single = DenseStore(7, HEADS), KdaStore(7, HEADS, readout=mode), KdaStore(7, HEADS, readout=mode)
    base.pack(initial, live)
    for store in (trial, single):
        store.copy_from(base, live, live)
    for _ in range(9):
        inp = sample(2, gate, loga, bias)
        base.step(inp, padded)
        assert not trial.step(inp, padded)[:, 1].count_nonzero().item()
    words = sample(2, gate, loga, bias)
    trial.step(words, live)  # Compile before capture. Restore the checkpoint and history below.
    trial.copy_from(base, live, live)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = trial.step(words, live)
    clocks = base.clock[live].tolist()
    assert clocks == trial.clock[live].tolist() == [9, 0]
    measurements, boundaries, writes = [], [], Counter()
    exact_boundary = 0
    ref_flat, actual_flat = [], []
    check_at = {0, 3, 7, 11, 14, 15}
    for _ in range(64):
        counts = base.clock[live].tolist()
        inp = sample(2, gate, loga, bias)
        for name in ("mixed_qkv", "a", "b"):
            words[name].copy_(inp[name])
        if any(step % 16 in check_at for step in counts):
            single.copy_from(base, live, live)
            direct_same_state = single.step(inp, live)
        expected = base.step(inp, live)
        graph.replay()
        assert torch.isfinite(actual).all().item() and torch.isfinite(expected).all().item()
        assert base.clock[live].tolist() == trial.clock[live].tolist()
        ref_flat.append(expected.detach().clone())
        actual_flat.append(actual.detach().clone())
        for row, step in enumerate(counts):
            slot = live[row:row+1]
            position = step % 16
            if position in check_at:
                metrics = dict(slot=int(slot.item()), position=position + 1, start_clock=step,
                               readout=error(direct_same_state[:, row], expected[:, row]))
                if position == 15:
                    exact_boundary += 1
                    assert torch.equal(direct_same_state[:, row], expected[:, row])
                    assert all(torch.equal(t[slot], o[slot]) for t, o in zip(single.packed(), base.packed()))
                else:
                    assert torch.equal(single.keys[slot, :, position], base.keys[slot, :, position])
                    assert torch.equal(single.decays[slot, :, position], base.decays[slot, :, position])
                    metrics["update"] = error(single.deltas[slot, :, position], base.deltas[slot, :, position])
                measurements.append(metrics)
            if position == 15:
                writes[int(slot.item())] += 1
                boundaries.append(error(reconstructed(trial, slot), reconstructed(base, slot)))
    readout_error = error(torch.cat(actual_flat), torch.cat(ref_flat))
    worst_same = max(item["readout"][0] for item in measurements)
    worst_state = max(item[0] for item in boundaries)
    assert exact_boundary == 8 and set(writes.values()) == {4}
    assert worst_same <= .006 and readout_error[0] <= .006 and worst_state <= .025, (worst_same, readout_error, worst_state)
    # A second launch reverses row and slot order, preserving each stream's state.
    reverse = torch.tensor([1, 0], device="cuda")
    single.copy_from(trial, live, live)
    inp = sample(2, gate, loga, bias)
    swapped_inputs = dict(inp, **{name: inp[name].index_select(0, reverse) for name in ("mixed_qkv", "a", "b")})
    assert torch.equal(trial.step(inp, live), single.step(swapped_inputs, live.flip(0))[:, reverse])
    return dict(pass_=True, mode=mode, gate=gate, graph_replays=64, slots=[5, 2], clocks_at_start=clocks,
                w16_writes=writes, exact_w16_same_input=exact_boundary, padded_row_zero=True,
                slot_order_swap_exact=True, rolling_readout_error=readout_error, worst_same_input_l2=worst_same,
                rolling_boundary_state_error=boundaries, samples=measurements)


def graph_time(row_count, modes):
    torch.manual_seed(2016)
    active = torch.arange(1, row_count + 1, device="cuda", dtype=torch.int32)
    loga = torch.linspace(-4, 1, HEADS, device="cuda")
    bias = torch.randn(HEADS, K, device="cuda")
    store = DenseStore(row_count + 1, HEADS)
    data = torch.randn(row_count, HEADS, K, K, device="cuda") * .03125
    store.pack(data, active)
    del data
    # Reuse input storage, but vary the input and gate at every step of a W16 cycle.
    inputs = [sample(row_count, None, loga, bias) for _ in range(16)]
    graphs = {}
    for mode in modes:
        target = DenseStore(row_count + 1, HEADS) if mode == "dense" else KdaStore(row_count + 1, HEADS, readout=mode)
        target.copy_from(store, active, active)
        for row in inputs:
            target.step(row, active)
        target.copy_from(store, active, active)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for row in inputs:
                target.step(row, active)
        graphs[mode] = (graph, target)
    samples = {mode: [] for mode in modes}
    for repeat in range(5):
        for mode in (modes[repeat % len(modes):] + modes[:repeat % len(modes)]):
            graph, target = graphs[mode]
            target.copy_from(store, active, active)
            graph.replay()
            start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(8):
                graph.replay()
            stop.record()
            stop.synchronize()
            assert (target.clock[active] == 144).all().item()
            samples[mode].append(start.elapsed_time(stop) * 1.e3 / 128)
    return dict(batch=row_count, w16_steps=128, us_per_batched_layer_step=samples,
                medians_us={key:median(values) for key, values in samples.items()})


def main():
    parser = ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--modes", nargs="+", default=["direct", "mma"])
    parser.add_argument("--batches", nargs="*", type=int, default=[32, 128, 256])
    args = parser.parse_args()
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (12, 0)
    checks = []
    accepted = []
    for mode in args.modes:
        try:
            for gate in (None, -5.):
                result = qualify(mode, gate)
                checks.append(result)
                print("PASS", mode, gate, result["rolling_readout_error"], flush=True)
        except Exception:
            checks.append(dict(mode=mode, pass_=False, traceback=traceback.format_exc()))
            print("FAILED", mode, checks[-1]["traceback"], flush=True)
        else:
            accepted.append(mode)
    timing = []
    for batch in args.batches:
        row = graph_time(batch, ["dense", *accepted])
        timing.append(row)
        print("LAYER", batch, row["medians_us"], flush=True)
    scores = {mode: math.prod(row["medians_us"][mode] / row["medians_us"]["dense"] for row in timing)
              ** (1. / max(1, len(timing))) for mode in accepted}
    args.output.write_text(json.dumps(dict(gpu=torch.cuda.get_device_name(), checks=checks, timing=timing,
            order_by_geometric_mean_layer_time=sorted(scores, key=scores.get), relative_layer_time=scores), indent=2) + "\n")
    assert accepted, checks


if __name__ == "__main__":
    main()
