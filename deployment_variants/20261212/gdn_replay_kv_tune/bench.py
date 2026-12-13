"""Paired graph timings on the real physical Q/K/V snapshots."""

from argparse import ArgumentParser
from collections import defaultdict
import csv
from hashlib import file_digest
import json
from math import ceil
import os
from pathlib import Path
from random import Random
from statistics import median

import torch

from capture import POINTS
from runner import write


GROUP_SPLITS = (2, 4, 8, 16, 32)
REPS = 21
SEED = 2633


def assemble(snapshot):
    q = snapshot["q"].cuda()
    positions = snapshot["slots"].cuda()
    length = snapshot["history"]
    assert q.dtype == torch.bfloat16 and q.shape == (4, 16, 256)
    assert positions.numel() == positions.unique().numel() == length + 4
    assert snapshot["page_size"] == 1 and snapshot["batch"] == 1
    if snapshot["mask"] is not None:
        mask = snapshot["mask"]
        assert mask[:, :length].all()
        assert torch.equal(mask[:, length:], torch.ones_like(mask[:, length:]).tril())
    keys = torch.zeros((snapshot["cache_rows"], 4, 256), dtype=q.dtype, device="cuda")
    values = torch.zeros_like(keys)
    keys.index_copy_(0, positions, snapshot["keys"].cuda())
    values.index_copy_(0, positions, snapshot["values"].cuda())
    assert torch.equal(keys[positions[-4:]].cpu(), snapshot["k"])
    assert torch.equal(values[positions[-4:]].cpu(), snapshot["v"])
    return q, keys, values, positions


def dense(snapshot):
    q = snapshot["q"].double()
    out = q.new_empty(q.shape)
    n = snapshot["history"]
    visible = torch.arange(n + 4)[None, :] <= n + torch.arange(4)[:, None]
    for g in range(4):
        start, stop = 4 * g, 4 * (g + 1)
        rows = q[:, start:stop].reshape(16, 256)
        k = snapshot["keys"][:, g].double()
        v = snapshot["values"][:, g].double()
        scores = (rows @ k.T) * snapshot["score_scale"]
        scores.masked_fill_(~visible.repeat_interleave(4, dim=0), -torch.inf)
        out[:, start:stop] = (torch.softmax(scores, dim=1) @ v).view(4, 4, 256)
    return out


def make_grouped(splits, q, k, v, keys, values, qo, kv, indices, scale, out):
    from sglang.kernels.ops.attention.verify_mla import VerifyMLA, block_config

    class FixedSplits(VerifyMLA):
        def _alloc(self, size):
            super()._alloc(size)
            self.att_out = torch.empty_like(self.att_out, dtype=torch.float32)

        def _num_splits(self, _bs):
            return splits

    heads, tokens, warps = block_config(256)
    kernel = FixedSplits(1, 16, 256, 256, 4, device=q.device, block_h=heads, block_n=tokens,
                         num_warps=warps, kv_group_num=4)

    def run():
        return kernel(q, k, v, keys, values, qo, kv, indices, scale, o_out=out, is_causal=True)

    return run, out, dict(configured_splits=splits, active_splits=splits, partial="float32", merge="float32")


def make_flashinfer(fixed, q, keys, values, slots, scale, workspace):
    from flashinfer import BatchPrefillWithPagedKVCacheWrapper
    from upstream import register_fp32_output

    register_fp32_output()
    length = slots.numel()
    out = torch.empty_like(q)
    out32 = torch.empty_like(q, dtype=torch.float32)
    qo = torch.tensor([0, 4], dtype=torch.int32, device=q.device)
    kv = torch.tensor([0, length], dtype=torch.int32, device=q.device)
    idx = slots.int()
    last = torch.ones(1, dtype=torch.int32, device=q.device)
    wrapper = BatchPrefillWithPagedKVCacheWrapper(
        workspace, "NHD", use_cuda_graph=True, qo_indptr_buf=torch.empty_like(qo),
        paged_kv_indptr_buf=torch.empty_like(kv), paged_kv_indices_buf=torch.empty_like(idx),
        paged_kv_last_page_len_buf=torch.empty_like(last), backend="fa2",
    )
    chunk = ceil(length / 16) if fixed else None
    wrapper.plan(qo, kv, idx, last, 16, 4, 256, 1, causal=True, sm_scale=scale,
                 q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16,
                 o_data_type=torch.float32, fixed_split_size=chunk)
    plan = list(wrapper._plan_info)
    assert len(plan) == 15 and plan[1] == 4 and plan[13]
    torch.cuda.synchronize()
    offset = plan[9]
    page_chunk = int(wrapper._pin_memory_int_workspace_buffer[offset:offset + 4].view(torch.int32)[0])
    count = ceil(length / page_chunk) if plan[14] else 1
    assert not fixed or count == 16
    assert torch.equal(wrapper._paged_kv_indices_buf, idx)
    paged = (keys.unsqueeze(1), values.unsqueeze(1))

    def run():
        wrapper.run(q, paged, out=out32)
        return out.copy_(out32)

    return run, out, dict(
        backend="FlashInfer FA2 paged append", plan=plan, planning_chunk=chunk, actual_pages_per_split=page_chunk,
        configured_splits=16 if fixed else None, active_splits=count, split_kv=bool(plan[14]),
        partial="float32", merge="float32", final_cast="bfloat16", plan_timed=False,
        binding="FA2 stock CUDA templates with process-local FP32 JIT type/URI registration",
    )


def cuda_kernels(fn):
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as profiler:
        fn()
        torch.cuda.synchronize()
    return sorted({item.name for item in profiler.events() if str(item.device_type).endswith("CUDA")})


def candidates(snapshot, q, keys, values, slots):
    from sglang.kernels.ops.attention.extend_attention import extend_attention_fwd

    n = snapshot["history"]
    k = snapshot["k"].cuda()
    v = snapshot["v"].cuda()
    qo = torch.tensor([0, 4], dtype=torch.int32, device=q.device)
    kv = torch.tensor([0, n], dtype=torch.int32, device=q.device)
    indices = slots[:-4]
    mask = snapshot["mask"].cuda().flatten() if snapshot["mask"] is not None else None
    mp = torch.tensor([0, 4 * (n + 4)], dtype=torch.int32, device=q.device)
    scale = snapshot["score_scale"]
    ref = torch.empty_like(q)

    def extend():
        extend_attention_fwd(q, k, v, ref, keys, values, qo, kv, indices, mask, True,
                             mp, 4, 1.0, 1.0, scale, page_size=1)
        return ref

    routes = {"extend": (extend, ref, dict(configured_splits=None, active_splits=1))}
    for splits in GROUP_SPLITS:
        routes[f"grouped-{splits}"] = make_grouped(
            splits, q, k, v, keys, values, qo, kv, indices, scale, torch.empty_like(q))
    issues = {}
    workspace = torch.empty(96 * 1024 * 1024, dtype=torch.uint8, device=q.device)
    for name, fixed in (("upstream-default", False), ("upstream-16", True)):
        try:
            fn, out, meta = make_flashinfer(fixed, q, keys, values, slots, scale, workspace)
            fn()
            torch.cuda.synchronize()
            meta["kernels"] = cuda_kernels(fn)
            assert any("BatchPrefill" in key for key in meta["kernels"]), meta
            if meta["split_kv"]:
                assert any("Merge" in key for key in meta["kernels"]), meta
            routes[name] = fn, out, meta
        except (KeyError, ValueError, TypeError, RuntimeError, AssertionError) as exc:
            issues[name] = f"{type(exc).__name__}: {exc}"
    return routes, issues, k, v, workspace


def tune_point(path, rng):
    snapshot = torch.load(path, weights_only=True, map_location="cpu")
    q, keys, values, locations = assemble(snapshot)
    ref = dense(snapshot)
    routes, issues, k, v, workspace = candidates(snapshot, q, keys, values, locations)
    # Keeping workspace alive is required for the already planned FA2 graphs.
    assert workspace.is_cuda
    numerical = {}
    for name, (fn, out, meta) in routes.items():
        fn()
        measured = out.cpu()
        delta = measured.double() - ref
        relative = float(delta.norm() / ref.norm().clamp_min(1e-12))
        assert torch.isfinite(measured).all() and relative < .01, (name, relative)
        if name == "grouped-16":
            assert torch.equal(measured, snapshot["captured_group16"]), "frozen replay changed the live baseline"
        # Change only the last candidate. Its future K/V must stay invisible to
        # query rows 0..2 for both the cached-suffix and the separated-suffix API.
        k0, v0 = k[-1].clone(), v[-1].clone()
        k[-1] = 16 * q[-1, ::4]
        v[-1] += 8
        keys[locations[-1]] = k[-1]
        values[locations[-1]] = v[-1]
        fn()
        mutated = out.cpu()
        k[-1], v[-1] = k0, v0
        keys[locations[-1]] = k0
        values[locations[-1]] = v0
        assert torch.equal(mutated[:3], measured[:3]) and not torch.equal(mutated[3], measured[3]), name
        numerical[name] = dict(relative_l2=relative, max_abs=float(delta.abs().max()),
                               future_suffix_excluded=True, **meta)

    graphs = {}
    for name, (fn, _, _) in routes.items():
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            fn()
        graphs[name] = graph
    torch.cuda.synchronize()
    # 96 MiB of unrelated traffic before each sample approximates layer-to-layer
    # cache eviction. This device work precedes the timer and is identical.
    evict = torch.zeros(24 * 1024 * 1024, dtype=torch.int32, device=q.device)
    records = []
    for rep in range(-3, REPS):
        order = list(graphs)
        rng.shuffle(order)
        collected = []
        for index, route in enumerate(order):
            evict.add_(1)
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            graphs[route].replay()
            end.record()
            collected.append((route, index, start, end))
        torch.cuda.synchronize()
        if rep >= 0:
            records.extend(dict(point=snapshot["point"], history=snapshot["history"], repeat=rep,
                                order=order, position=index, route=name, ms=start.elapsed_time(end))
                           for name, index, start, end in collected)
    return records, numerical, issues


def stats(records):
    buckets = defaultdict(list)
    for row in records:
        buckets[(row["route"], row["point"])].append(row["ms"])
    return {route: {str(p): dict(ms=median(buckets[(route, p)]), minimum=min(buckets[(route, p)]),
                                maximum=max(buckets[(route, p)]), repeats=len(buckets[(route, p)]))
                    for p in POINTS if (route, p) in buckets}
            for route in sorted({route for route, p in buckets})}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    root = args.root
    assert torch.cuda.device_count() == 1
    props = torch.cuda.get_device_properties(0)
    assert props.name == "NVIDIA GeForce RTX 4090" and (props.major, props.minor) == (8, 9)
    assert "GPU-" + str(props.uuid).removeprefix("GPU-") == os.environ["CUDA_VISIBLE_DEVICES"]
    capture = root / "results/capture"
    assert (root / "ops/capture.exit").read_text().strip() == "0"
    assert json.loads((capture / "complete.json").read_text())["output_tokens"] == 81920
    assert set(map(int, json.loads((capture / "snapshots.json").read_text()))) == set(POINTS)
    out = root / "results/selection"
    out.mkdir()
    rng = Random(SEED)
    records = []
    numerical = {}
    issues = {}
    snapshot_hashes = {}
    for p in POINTS:
        path = capture / f"point-{p}.pt"
        with path.open("rb") as f:
            snapshot_hashes[p] = file_digest(f, "sha256").hexdigest()
        point, proof, failed = tune_point(path, rng)
        records.extend(point)
        numerical[p], issues[p] = proof, failed
        write(out / f"point-{p}.json", dict(records=point, numerical=proof, unavailable=failed))
        print("ATTENTION_TIMING_DONE", p, stats(point), failed, flush=True)
    with (out / "timing.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    import flashinfer
    write(out / "selection.json", dict(gpu=str(props.uuid), torch=torch.__version__,
         flashinfer=flashinfer.__version__, stats=stats(records), numerical=numerical,
         unavailable=issues, exact_snapshot_sha256=snapshot_hashes, paired_repeat_seed=SEED))


if __name__ == "__main__":
    main()
