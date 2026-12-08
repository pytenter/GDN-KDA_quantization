"""Compare both target attention kernels on the same live 32K GDN Q/K/V."""

import argparse
from hashlib import sha256
import os
from pathlib import Path
import sys
from types import SimpleNamespace


# Set these before any import that can initialize vLLM or its worker.
os.environ.update(VLLM_USE_V2_MODEL_RUNNER="0", VLLM_ENABLE_V1_MULTIPROCESSING="0",
                  VLLM_PLUGINS="", VLLM_WORKER_MULTIPROC_METHOD="spawn",
                  FLASHINFER_CUDA_ARCH_LIST="12.0a", VLLM_USE_FLASHINFER_SAMPLER="0",
                  HF_HUB_OFFLINE="1", VLLM_GDN_DECODE_KERNEL="triton")

import torch
import triton
import triton.language as tl
from vllm.vllm_flash_attn import flash_attn_varlen_func

import grouped_target
import split_case
from target_adapter import LAYERS


BATCH, VERIFY_WIDTH = 32, 4
HEADS, HEAD_DIM = 16, 256
SHAPE = (BATCH * VERIFY_WIDTH, HEADS, HEAD_DIM)
ELEMENTS = SHAPE[0] * SHAPE[1] * SHAPE[2]
TILE = 1024
ATOL, RTOL, RELATIVE_FLOOR = 0.002, 0.02, 1e-6


@triton.jit
def _compare(Split, Reference, Maxima, Sums, Counts,
             LAYER: tl.constexpr, BLOCKS: tl.constexpr,
             N: tl.constexpr, HEADS: tl.constexpr, DIM: tl.constexpr,
             S0: tl.constexpr, S1: tl.constexpr, S2: tl.constexpr,
             R0: tl.constexpr, R1: tl.constexpr, R2: tl.constexpr,
             ATOL: tl.constexpr, RTOL: tl.constexpr, FLOOR: tl.constexpr, TILE: tl.constexpr):
    program = tl.program_id(0)
    index = program * TILE + tl.arange(0, TILE)
    row, head, channel = index // (HEADS * DIM), index // DIM % HEADS, index % DIM
    live = index < N
    a = tl.load(Split + row * S0 + head * S1 + channel * S2, live, 0).to(tl.float32)
    b = tl.load(Reference + row * R0 + head * R1 + channel * R2, live, 0).to(tl.float32)
    finite = (tl.abs(a) < float("inf")) & (tl.abs(b) < float("inf")) & live
    delta = tl.where(finite, tl.abs(a - b), 0.0)
    magnitude = tl.where(finite, tl.abs(b), 0.0)
    base = LAYER * BLOCKS + program
    max_abs = tl.max(delta, axis=0)
    max_rel = tl.max(delta / tl.maximum(magnitude, FLOOR), axis=0)
    tl.store(Maxima + base * 2, tl.maximum(tl.load(Maxima + base * 2), max_abs))
    tl.store(Maxima + base * 2 + 1, tl.maximum(tl.load(Maxima + base * 2 + 1), max_rel))
    tl.store(Sums + base * 2, tl.load(Sums + base * 2) + tl.sum(delta * delta, axis=0))
    tl.store(Sums + base * 2 + 1, tl.load(Sums + base * 2 + 1) + tl.sum(magnitude * magnitude, axis=0))
    samples = tl.sum(live.to(tl.int32), axis=0)
    exact = tl.sum((finite & (a == b)).to(tl.int32), axis=0)
    invalid = tl.sum((live & ~finite).to(tl.int32), axis=0)
    outliers = tl.sum((finite & (delta > ATOL + RTOL * magnitude)).to(tl.int32), axis=0)
    tl.store(Counts + base * 4, tl.load(Counts + base * 4) + samples)
    tl.store(Counts + base * 4 + 1, tl.load(Counts + base * 4 + 1) + exact)
    tl.store(Counts + base * 4 + 2, tl.load(Counts + base * 4 + 2) + invalid)
    tl.store(Counts + base * 4 + 3, tl.load(Counts + base * 4 + 3) + outliers)


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def run(args):
    blocks = triton.cdiv(ELEMENTS, TILE)
    maxima = torch.zeros((len(LAYERS), blocks, 2), dtype=torch.float32, device="cuda")
    sums = torch.zeros_like(maxima)
    counts = torch.zeros((len(LAYERS), blocks, 4), dtype=torch.int32, device="cuda")
    seen_capture = set()
    resets = 0
    native_split = grouped_target.target_attention
    native_reset = torch.cuda.reset_peak_memory_stats
    measure = split_case.long_case.stage0_case.run_case.measure
    original_steps = measure.STEPS

    def shadow(query, keys, values, starts, lengths, block_table, scale, *, out=None):
        # Only target_adapter invokes this grouped kernel. Use its own FA2 metadata
        # to follow the same graph-time shape and num_splits as the native backend.
        caller = sys._getframe(1)
        assert caller.f_globals.get("__name__") == "target_adapter"
        meta = caller.f_locals["attn_metadata"]
        layer = caller.f_locals["layer_index"]
        assert meta.causal is True and not meta.use_cascade and meta.max_query_len == VERIFY_WIDTH
        assert query.shape == SHAPE and query.dtype == keys.dtype == values.dtype == torch.bfloat16
        actual = native_split(query, keys, values, starts, lengths, block_table, scale, out=out)
        expected = flash_attn_varlen_func(
            q=query, k=keys, v=values, out=torch.empty_like(actual), num_splits=meta.max_num_splits,
            cu_seqlens_q=starts, seqused_k=lengths, block_table=block_table,
            max_seqlen_q=meta.max_query_len, max_seqlen_k=meta.max_seq_len,
            softmax_scale=scale, causal=True, fa_version=2,
        )
        if torch.cuda.is_current_stream_capturing():
            seen_capture.add(layer)
        _compare[(blocks,)](actual, expected, maxima, sums, counts, LAYERS.index(layer), blocks,
                            ELEMENTS, HEADS, HEAD_DIM, *actual.stride(), *expected.stride(),
                            ATOL, RTOL, RELATIVE_FLOOR, TILE, num_warps=4)
        return actual

    def reset(*pos, **kwargs):
        nonlocal resets
        if (sys._getframe(1).f_globals.get("__name__") == "split_case"
                and sys._getframe(2).f_globals.get("__name__") == "run_case"
                and sys._getframe(3).f_globals.get("__name__") == "measure"):
            for tensor in (maxima, sums, counts):
                tensor.zero_()
            resets += 1
        return native_reset(*pos, **kwargs)

    grouped_target.target_attention = shadow
    torch.cuda.reset_peak_memory_stats = reset
    measure.STEPS = args.steps
    try:
        split_case.run(SimpleNamespace(backend="split", variant="full_b", batch=BATCH,
                                       repeat=1, check=False, base=args.base, out=args.out))
    finally:
        grouped_target.target_attention = native_split
        torch.cuda.reset_peak_memory_stats = native_reset
        measure.STEPS = original_steps

    read = split_case.long_case.stage0_case.run_case.read
    timing = read(args.out / "timing.json")
    proof = read(args.out / "target_verifier.json")
    before, after = (proof[key]["layers"] for key in ("before", "after"))
    assert resets == 1 and seen_capture == set(LAYERS)
    assert timing["active_rows"] == [[BATCH, BATCH * VERIFY_WIDTH, args.steps]]
    assert timing["graph_replays"] == args.steps and timing["preemptions"] == 0
    assert after.keys() == before.keys()
    assert {row["layer_id"] for row in after.values()} == set(LAYERS)
    for name, row in after.items():
        assert row["rounds"] - before[name]["rounds"] == args.steps
        assert row["full_batch_rounds"] - before[name]["full_batch_rounds"] == args.steps
        assert min(row["last_sequence_lengths"]) >= split_case.long_case.LENGTH

    maximum = maxima.amax(1).tolist()
    summed = sums.sum(1, dtype=torch.float64).tolist()
    counted = counts.sum(1, dtype=torch.int64).tolist()
    layers = {}
    for index, layer in enumerate(LAYERS):
        total, exact, nonfinite, outliers = counted[index]
        assert total == args.steps * ELEMENTS
        max_abs, max_rel = maximum[index]
        diff2, reference2 = summed[index]
        finite = total - nonfinite
        layers[str(layer)] = dict(
            samples=total, exact_bf16=exact, nonfinite=nonfinite, tolerance_outliers=outliers,
            tolerance_pass=nonfinite == 0 and outliers == 0,
            max_absolute=max_abs, max_relative_divisor_floored=max_rel,
            rmse=(diff2 / finite)**0.5 if finite else None,
            relative_l2=(diff2 / reference2)**0.5 if reference2 else None,
        )

    manifest = args.out / "manifest.json"
    data = read(manifest)
    data["same_qkv_diagnostic"] = True
    measure.save(manifest, data)
    receipt = dict(
        diagnostic_only=True, model=data["model"], policy="B", context_tokens=split_case.long_case.LENGTH,
        batch=BATCH, same_query_and_native_paged_kv=True, verification_width=VERIFY_WIDTH,
        graph_replays=args.steps, comparison="16-way grouped BF16 output versus pinned native FA2 BF16 output",
        tolerance=dict(atol=ATOL, rtol=RTOL, relative_divisor_floor=RELATIVE_FLOOR),
        layers=layers, all_within_tolerance=all(row["tolerance_pass"] for row in layers.values()),
        hashes={name: sha(args.out / name) for name in ("manifest.json", "target_verifier.json")},
        shadow_source_sha256=sha(Path(__file__)), target_sources=split_case.source_hashes(),
    )
    measure.save(args.out / "shadow_target.json", receipt)
    print("SHADOW DONE", args.out / "shadow_target.json", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--steps", type=int, choices=(16, 32, 64), default=64)
    parser.add_argument("--base", type=Path,
                        default=Path(split_case.long_case.stage0_case.run_case.measure.DEFAULT_BASE))
    run(parser.parse_args())


if __name__ == "__main__":
    main()
