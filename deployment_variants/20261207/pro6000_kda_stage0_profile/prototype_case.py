"""Qualify, profile, or benchmark sampled-row Ling stage zero."""

import argparse
from hashlib import sha256
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

from profile_case import HERE, measure, read, run_f, run as profile


def source_hashes():
    return {p.name: sha256(p.read_bytes()).hexdigest()
            for p in (HERE / "sampled_stage0.py", HERE / "prototype_case.py")}


def run(args):
    import os

    os.environ.update(VLLM_USE_V2_MODEL_RUNNER="0", VLLM_ENABLE_V1_MULTIPROCESSING="0",
                      VLLM_PLUGINS="", VLLM_USE_BREAKABLE_CUDAGRAPH="0", HF_HUB_OFFLINE="1")
    import torch
    from vllm.forward_context import get_forward_context
    from vllm.v1.engine.llm_engine import LLMEngine

    from fast_rift import FastTargetGuided
    import sampled_stage0

    check = args.mode == "check"
    snapshots = []
    step = -1
    timed = False
    native_step = LLMEngine.step
    native_reset = torch.cuda.reset_peak_memory_stats
    execute = FastTargetGuided.execute

    def reset(*pos, **kw):
        nonlocal timed, step
        frame = sys._getframe(1)
        while frame is not None:
            if frame.f_globals.get("__name__") == "measure" and "starts" in frame.f_locals:
                timed, step = True, -1
                break
            frame = frame.f_back
        return native_reset(*pos, **kw)

    def replay_step(engine):
        nonlocal step
        if timed:
            step += 1
        return native_step(engine)

    def shadow_model(state, forward, kwargs, stage, shape):
        sampled = execute(state, forward, kwargs, stage, shape)
        if not timed or stage or step not in (0, 1, 16, 32, 48, 63):
            return sampled
        assert isinstance(sampled, torch.Tensor) and len(state.requests) == args.batch
        selected, _ = state._sampled[args.batch]
        [name] = state.proposer._draft_attn_layer_names
        context = get_forward_context()
        cache = context.no_compile_layers[name].kv_cache
        slots = context.slot_mapping[name]
        slots = slots[slots >= 0].long().unique()
        page, offset = slots // cache.shape[1], slots % cache.shape[1]
        values = cache[page, offset].clone()
        candidate = sampled.index_select(0, selected).clone()
        counts, budget = state.fast_read_counts.clone(), state.fast_budget_counts.clone()
        state._stage0_force_full = True
        try:
            reference = forward(**kwargs).index_select(0, selected)
            exact_writes = torch.equal(cache[page, offset], values)
        finally:
            cache[page, offset] = values
            state.fast_read_counts.copy_(counts)
            state.fast_budget_counts.copy_(budget)
            state._stage0_force_full = False
        a, b = (state.proposer.model.compute_logits(h) for h in (reference, candidate))
        assert torch.isfinite(a).all() and torch.isfinite(b).all()
        snapshots.append(dict(round=step, batch=args.batch, nv_slots=slots.numel(), kv_bytes_exact=exact_writes,
                              hidden_exact=torch.equal(reference, candidate), logits_exact=torch.equal(a, b),
                              logits_max_abs=(a.float() - b.float()).abs().max().item(),
                              greedy_exact=torch.equal(a.argmax(-1), b.argmax(-1))))
        return sampled

    params = SimpleNamespace(base=args.base, out=args.out, model="kda", length=args.length,
                             batch=args.batch, repeat=args.repeat, check=args.batch == 2, arm="F")
    with sampled_stage0.install(shadow=check):
        if check:
            with (patch.object(torch.cuda, "reset_peak_memory_stats", reset),
                  patch.object(LLMEngine, "step", replay_step),
                  patch.object(FastTargetGuided, "execute", shadow_model)):
                run_f(params)
        elif args.mode == "profile":
            profile(params)
        else:
            run_f(params)

    timing = read(args.out / "timing.json")
    a, b = (timing["selection_" + edge]["sampled_stage0"] for edge in ("before", "after"))
    actual = {key: b[key] - a[key] for key in a if key != "shadow"}
    assert actual["stage0_forwards"] == measure.STEPS
    assert actual["packed_write_slots"] == actual["read_query_rows"] * 4 == args.batch * measure.STEPS * 4
    assert 0 < actual["valid_write_slots"] <= actual["packed_write_slots"]
    assert actual["exact_shadow_rows"] == (args.batch * measure.STEPS if check else 0)
    if check:
        assert len(snapshots) == 6
        assert all(p["kv_bytes_exact"] and p["logits_exact"] and p["greedy_exact"] for p in snapshots)
    measure.save(args.out / "sampled_stage0.json", dict(variant="one_sampled_mla_read_per_request",
                 mode=args.mode, length=args.length, batch=args.batch, source_sha256=source_hashes(),
                 decode_counts=actual, fixed_input_shadow=snapshots))
    path = args.out / "manifest.json"
    manifest = read(path)
    manifest["sampled_stage0"] = dict(mode=args.mode, hashes=source_hashes())
    measure.save(path, manifest)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--base", type=Path, default=Path(measure.DEFAULT_BASE))
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--length", choices=(4096, 8192), type=int, required=True)
    cli.add_argument("--batch", choices=(2, 64), type=int, required=True)
    cli.add_argument("--repeat", type=int, required=True)
    cli.add_argument("--mode", choices=("check", "profile", "formal"), required=True)
    args = cli.parse_args()
    if args.mode != "check":
        assert args.batch == 64 and args.repeat in (1, 2, 3)
    run(args)


if __name__ == "__main__":
    main()
