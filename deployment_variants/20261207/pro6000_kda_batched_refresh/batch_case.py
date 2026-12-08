"""Run the GPU-batched refresh with the frozen sampled Ling drafter and target."""

import argparse
from hashlib import sha256
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch


HERE = Path(__file__).resolve().parent
sys.path[1:1] = [str(HERE.parent / name) for name in
                  ("pro6000_kda_stage0_profile", "pro6000_kda_f_optimized")]
from prototype_case import run as run_serial
from optimized_case import kda_case, measure, read


def source_hashes():
    files = ("batch_case.py", "batch_rank.py", "batched_refresh.py")
    return {name: sha256((HERE / name).read_bytes()).hexdigest() for name in files}


def validate(path, batch, check):
    timing = read(path / "timing.json")
    target = read(path / "target_mla_graph.json")
    state = read(path / "state_path.json")
    rank = read(path / "batched_refresh.json")
    start, end = timing["selection_before"], timing["selection_after"]
    assert timing["active_rows"] == [[batch, batch * 4, measure.STEPS]] and timing["preemptions"] == 0
    assert timing["graph_replays_per_round"] == [4] * measure.STEPS
    assert target["after"]["rounds"] - target["before"]["rounds"] == measure.STEPS
    assert target["after"]["backend"] == "TRITON_MLA" and batch * 4 in target["after"]["query_shapes"]
    assert target["after"]["width"] == 4 and ".layers.23." in target["after"]["target_layer"]
    lengths = target["after"]["first_request_prefixes"]
    assert lengths == list(range(lengths[0], lengths[0] + 4))
    assert start["budget"] == end["budget"] == 2048 and start["initial"] == end["initial"] == batch
    assert end["dense_decode_reads"] == start["dense_decode_reads"]
    assert end["draft_graph"]["captures"] == start["draft_graph"]["captures"] == [1, 1, 1]
    for key in ("replays", "indexed_forwards"):
        assert [z-a for a,z in zip(start["draft_graph"][key], end["draft_graph"][key])] == [measure.STEPS] * 3
    assert [z-a for a,z in zip(start["history_budget_reads"], end["history_budget_reads"])] == [batch * measure.STEPS] * 3
    assert end["last_refresh"]["source"] == "target"
    assert end["last_refresh"]["query_position"] + 1 == end["last_refresh"]["history"]
    assert end["last_refresh"]["selected_shape"] == [1, 1024]
    assert end["last_refresh"]["selected_max"] < end["last_refresh"]["history"] - 1024
    a, b = start["sampled_stage0"], end["sampled_stage0"]
    assert b["read_query_rows"] - a["read_query_rows"] == batch * measure.STEPS
    assert b["packed_write_slots"] - a["packed_write_slots"] == batch * 4 * measure.STEPS
    assert b["exact_shadow_rows"] - a["exact_shadow_rows"] == (batch * measure.STEPS if check else 0)
    assert rank["timed_refreshes"] == end["refreshes"] - start["refreshes"] > 0
    assert rank["prefill_calls"] == batch and rank["mixed_serial_calls"] == rank["rebinds"] == 0
    assert rank["shadow_exact"] == (end["refreshes"] if check else 0)
    assert rank["timed_host_checks"] == measure.STEPS
    assert rank["timed_launches"] + rank["timed_host_skips"] == measure.STEPS
    assert state["precision"] == "lq" and len(state["layers"]) == len(kda_case.TARGET_LAYERS)
    assert all(v["author_decode_calls"] == 4 and v["whole_slot_dequantize_calls"] == 0
               and v["residual_dtype"] == "torch.int8" and v["writeback_window"] == 16 and v["rank"] == 4
               for v in state["layers"].values())


def run_device(args, checking):
    import torch
    import batched_refresh
    import rift_vllm
    import sampled_stage0
    from fast_rift import install_target_guided
    from kda_mla_graph import install_causal_mla_graph

    original_install = measure.install_lq
    original_reset = torch.cuda.reset_peak_memory_stats
    mla = install_causal_mla_graph()
    target_before = None

    def begin(*pos, **kw):
        nonlocal target_before
        if sys._getframe(1).f_globals.get("__name__") == "measure":
            target_before = mla()
        return original_reset(*pos, **kw)

    with patch.object(kda_case, "BATCH", args.batch):
        bind, state_receipt, state_type, decode, dequantize = kda_case.state_probe("lq", "F")

        def install(*pos, **kw):
            result = original_install(*pos, **kw)
            bind()
            return result

        with (batched_refresh.install(shadow=checking) as audit,
              sampled_stage0.install(shadow=checking),
              patch.object(rift_vllm, "install_target_guided", install_target_guided),
              patch.object(measure, "WARM", 16 if args.batch == 2 else measure.WARM),
              patch.object(measure, "install_lq", install),
              patch.object(state_type, "decode", decode),
              patch.object(state_type, "dequantize", dequantize),
              patch.object(torch.cuda, "reset_peak_memory_stats", begin)):
            try:
                measure.run(SimpleNamespace(base=args.base, out=args.out, model="kda", precision="lq",
                                            strategy="F", length=args.length, batch=args.batch, repeat=args.repeat,
                                            diagnostic=False))
            finally:
                if args.out.is_dir() and checking:
                    measure.save(args.out / "rank_shadow.json", audit)
        measure.save(args.out / "state_path.json", state_receipt())
    measure.save(args.out / "target_mla_graph.json", dict(before=target_before, after=mla()))
    timing = read(args.out / "timing.json")
    a, b = (timing["selection_"+edge]["batched_refresh"] for edge in ("before", "after"))
    assert b["warmed"] and len(audit["mismatches"]) == 0
    measure.save(args.out / "batched_refresh.json", dict(
        implementation="batch_rank.BatchRank", prefill_calls=audit["initial_calls"],
        mixed_serial_calls=audit["mixed_serial_calls"], rebinds=audit["rebinds"],
        timed_refreshes=b["refreshes"]-a["refreshes"], timed_launches=b["launches"]-a["launches"],
        timed_nonempty_launches=b["nonempty_launches"]-a["nonempty_launches"], max_due=b["max_due"],
        timed_host_checks=b["host_checks"]-a["host_checks"], timed_host_skips=b["host_skips"]-a["host_skips"],
        shadow_exact=audit["sampled"], checked_host_bound_rows=audit["checked_bounds"],
        refresh_acceptance_lengths_copied_to_host_in_timed_batched_path=0 if not checking else "shadow only"))
    validate(args.out, args.batch, checking)


def run(args):
    os.environ.update(VLLM_USE_V2_MODEL_RUNNER="0", VLLM_ENABLE_V1_MULTIPROCESSING="0",
                      VLLM_PLUGINS="", VLLM_WORKER_MULTIPROC_METHOD="spawn",
                      FLASHINFER_CUDA_ARCH_LIST="12.0a", VLLM_USE_FLASHINFER_SAMPLER="0",
                      VLLM_USE_BREAKABLE_CUDAGRAPH="0", HF_HUB_OFFLINE="1",
                      PRO6000_GDN_SHARED_VERIFY="0", PRO6000_GDN_FUSED_VERIFY="0")
    import torch
    from fast_rift import FastTargetGuided
    from vllm.v1.engine.llm_engine import LLMEngine

    frames, spans = [], []
    native_step, native_reset, native_start = LLMEngine.step, torch.cuda.reset_peak_memory_stats, FastTargetGuided.start
    checking = args.mode == "check"
    profiling = args.mode == "profile"
    timed = False
    warm = []

    def clock(*pos, **kw):
        nonlocal timed, warm
        caller = sys._getframe(1)
        while caller is not None:
            if caller.f_globals.get("__name__") == "measure" and "starts" in caller.f_locals:
                timed, warm = True, frames[:]
                frames.clear()
                break
            caller = caller.f_back
        return native_reset(*pos, **kw)

    def step(engine):
        out = native_step(engine)
        frames.append({r.request_id: list(r.outputs[0].token_ids) for r in out if r.outputs and r.outputs[0].token_ids})
        return out

    def timer(state, bound):
        if not (profiling and timed):
            return native_start(state, bound)
        a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        a.record()
        wall = time.perf_counter()
        result = native_start(state, bound)
        b.record()
        spans.append((a, b, (time.perf_counter() - wall) * 1000))
        return result

    with (patch.object(LLMEngine, "step", step if checking else native_step),
          patch.object(torch.cuda, "reset_peak_memory_stats", clock if checking or profiling else native_reset),
          patch.object(FastTargetGuided, "start", timer if profiling else native_start)):
        if args.arm == "batched":
            run_device(args, checking)
        else:
            run_serial(SimpleNamespace(base=args.base, out=args.out, batch=args.batch, length=args.length,
                                       repeat=args.repeat, mode="check" if checking else "formal"))
    if checking:
        timing = read(args.out / "timing.json")
        assert len(frames) == measure.STEPS and all(len(f) == args.batch for f in frames)
        assert [sum(map(len, f.values())) for f in frames] == timing["per_round"]
        measure.save(args.out / "replay.json", dict(warm_frames=warm, rounds=frames,
                     acceptance=[{rid: len(tokens)-1 for rid, tokens in f.items()} for f in frames]))
    if profiling:
        assert len(spans) == measure.STEPS
        torch.cuda.synchronize()
        measure.save(args.out / "refresh_profile.json", dict(arm=args.arm, length=args.length, batch=args.batch,
                     repeat=args.repeat, gpu_ms=[a.elapsed_time(b) for a,b,_ in spans],
                     host_ms=[c for _,_,c in spans], includes_full_proposer_start=True))
    manifest_path = args.out / "manifest.json"
    manifest = read(manifest_path)
    manifest["refresh_variant"] = dict(arm=args.arm, mode=args.mode, hashes=source_hashes())
    measure.save(manifest_path, manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path(measure.DEFAULT_BASE))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arm", choices=("serial", "batched"), required=True)
    parser.add_argument("--mode", choices=("check", "profile", "formal"), required=True)
    parser.add_argument("--length", type=int, choices=(4096, 8192), required=True)
    parser.add_argument("--batch", type=int, choices=(2, 64), required=True)
    parser.add_argument("--repeat", type=int, required=True)
    args = parser.parse_args()
    assert (args.batch == 64 and args.repeat in (1, 2, 3)) or args.mode == "check"
    run(args)


if __name__ == "__main__":
    main()
