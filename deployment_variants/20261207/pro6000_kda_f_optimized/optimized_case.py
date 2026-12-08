"""Run graph-based Ling F with a one-scan refresh on the original target path."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch


HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "pro6000_vllm_lq"
FAST = HERE.parent / "pro6000_vllm_lq_fast_f"
BATCH64 = HERE.parent / "pro6000_batch64"
sys.path[1:1] = [str(p) for p in (BASE, FAST, BATCH64)]
import kda_case
import measure


def read(path):
    return json.loads(path.read_bytes())


def source_hashes():
    files = (HERE / "optimized_case.py", HERE / "ranking.py", FAST / "fast_rift.py",
             FAST / "grouped_draft_attention.py", BATCH64 / "kda_case.py")
    return {str(p.relative_to(HERE.parent)): sha256(p.read_bytes()).hexdigest() for p in files}


def validate_decode(out, batch, capture_path):
    timing = read(out / "timing.json")
    target = read(out / "target_mla_graph.json")
    first, last = (timing["selection_" + edge] for edge in ("before", "after"))
    assert timing["active_rows"] == [[batch, batch * 4, measure.STEPS]]
    assert timing["graph_replays_per_round"] == [4] * measure.STEPS and timing["preemptions"] == 0
    before, after = target["before"], target["after"]
    assert after["backend"] == "TRITON_MLA" and after["rounds"] - before["rounds"] == measure.STEPS
    assert after["width"] == 4 and batch * 4 in after["query_shapes"]
    assert ".layers.23." in after["target_layer"]
    prefixes = after["first_request_prefixes"]
    assert prefixes == list(range(prefixes[0], prefixes[0] + 4))
    assert last["budget"] == first["budget"] == 2048
    assert last["initial"] == first["initial"] == batch
    assert last["dense_decode_reads"] == first["dense_decode_reads"]
    refresh = last["last_refresh"]
    assert refresh["source"] == "target" and refresh["query_position"] + 1 == refresh["history"]
    assert refresh["selected_shape"] == [1, 1024] and refresh["selected_max"] < refresh["history"] - 1024
    assert last["last_read"]["indexed_width"] == 2052 and last["last_read"]["kv_heads"] == 1
    graphs = [x["draft_graph"] for x in (first, last)]
    assert graphs[0]["captures"] == graphs[1]["captures"] == [1, 1, 1]
    for key in ("replays", "indexed_forwards"):
        assert [b - a for a, b in zip(graphs[0][key], graphs[1][key])] == [measure.STEPS] * 3
    assert [b - a for a, b in zip(first["history_budget_reads"], last["history_budget_reads"])] == [batch * measure.STEPS] * 3
    rank = read(out / "refresh_kernel.json")
    assert rank["timed_refreshes"] == last["refreshes"] - first["refreshes"] > 0
    assert rank["prefill_calls"] == batch and rank["warmed_page_alignments"] > 0
    assert rank["shadow_exact"] == (last["refreshes"] if capture_path else 0)
    probe = read(out / "state_path.json")
    assert probe["precision"] == "lq" and len(probe["layers"]) == len(kda_case.TARGET_LAYERS)
    assert all(v["author_decode_calls"] == 4 and v["whole_slot_dequantize_calls"] == 0
               and v["residual_dtype"] == "torch.int8" and v["writeback_window"] == 16 and v["rank"] == 4
               for v in probe["layers"].values())
    return timing


def run(args):
    os.environ.update(VLLM_USE_V2_MODEL_RUNNER="0", VLLM_ENABLE_V1_MULTIPROCESSING="0",
                      VLLM_PLUGINS="", VLLM_WORKER_MULTIPROC_METHOD="spawn",
                      FLASHINFER_CUDA_ARCH_LIST="12.0a", VLLM_USE_FLASHINFER_SAMPLER="0",
                      HF_HUB_OFFLINE="1", VLLM_USE_BREAKABLE_CUDAGRAPH="0",
                      PRO6000_GDN_SHARED_VERIFY="0", PRO6000_GDN_FUSED_VERIFY="0")
    import torch
    from vllm.v1.engine.llm_engine import LLMEngine

    import rift_vllm
    from fast_rift import FastTargetGuided, install_target_guided
    from kda_mla_graph import install_causal_mla_graph
    import ranking

    mla = install_causal_mla_graph()
    before, frames, shadow, events = {}, [], [], []
    prefill = refreshes = warmed = 0
    original_reset, original_step = torch.cuda.reset_peak_memory_stats, LLMEngine.step
    original_rank, original_start, original_install = (rift_vllm.rank_remote,
                                                       FastTargetGuided.start, measure.install_lq)

    def rank(query, positions, key_cache, page_table, history, scale):
        nonlocal prefill, refreshes
        if query.shape[0] == 64:
            prefill += 1
            return original_rank(query, positions, key_cache, page_table, history, scale)
        assert not torch.cuda.is_current_stream_capturing()
        if args.check:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
        picked = ranking.rank_remote(query, positions, key_cache, page_table, history, scale)
        refreshes += 1
        if args.check:
            end.record()
            events.append((start, end))
            old = original_rank(query, positions, key_cache, page_table, history, scale)
            assert torch.equal(old, picked), f"One-scan rank changed the selected blocks at history {history}"
            shadow.append(history)
        return picked

    def warm_pages(state, bound):
        nonlocal warmed
        original_start(state, bound)
        if not warmed and len(state.requests) == args.batch and not any(state.prefilling):
            keys, _ = rift_vllm._mla_cache(state.target)
            tables = state.target_table(state.requests)
            warmed = ranking.warm(keys, tables, args.length)

    def reset(*pos, **kw):
        if sys._getframe(1).f_globals.get("__name__") == "measure":
            before.update(target=mla(), frame=len(frames), refreshes=refreshes)
        return original_reset(*pos, **kw)

    def trace_step(engine):
        outputs = original_step(engine)
        frames.append({row.request_id: list(row.outputs[0].token_ids)
                       for row in outputs if row.outputs and row.outputs[0].token_ids})
        return outputs

    with patch.object(kda_case, "BATCH", args.batch):
        bind, state_receipt, state_type, decode, dequantize = kda_case.state_probe("lq", "F")

        def install(*pos, **kw):
            result = original_install(*pos, **kw)
            bind()
            return result

        with (patch.object(rift_vllm, "install_target_guided", install_target_guided),
              patch.object(rift_vllm, "rank_remote", rank),
              patch.object(FastTargetGuided, "start", warm_pages),
              patch.object(measure, "WARM", 16 if args.check else measure.WARM),
              patch.object(measure, "install_lq", install),
              patch.object(state_type, "decode", decode),
              patch.object(state_type, "dequantize", dequantize),
              patch.object(LLMEngine, "step", trace_step if args.check else original_step),
              patch.object(torch.cuda, "reset_peak_memory_stats", reset)):
            measure.run(SimpleNamespace(model="kda", precision="lq", strategy="F", out=args.out,
                                        base=args.base, length=args.length, batch=args.batch,
                                        repeat=args.repeat, diagnostic=False))
        measure.save(args.out / "state_path.json", state_receipt())

    measure.save(args.out / "target_mla_graph.json", dict(before=before["target"], after=mla()))
    measure.save(args.out / "refresh_kernel.json", dict(implementation="ranking.rank_remote",
                 history_budget=2048, prefill_calls=prefill, target_refreshes=refreshes,
                 timed_refreshes=refreshes-before["refreshes"], shadow_exact=len(shadow),
                 shadow_histories=shadow, warmed_page_alignments=warmed,
                 diagnostic_rank_gpu_ms=[a.elapsed_time(b) for a, b in events]))
    timing = validate_decode(args.out, args.batch, args.check)
    manifest_path = args.out / "manifest.json"
    manifest = read(manifest_path)
    assert manifest["config"]["kv_cache_memory_bytes"] == 40 * 2**30
    assert args.length <= read(args.out / "target_mla_graph.json")["after"]["first_request_prefixes"][0]
    manifest["optimized_f"] = dict(draft="grouped_latent_paged_mla_graphs", target="native_full_paged_triton_mla",
                                   prefill_selection="original_draft_query_64", decode_refresh="one_target_key_scan",
                                   draft_budget=2048, checking=args.check, source_sha256=source_hashes())
    if args.check:
        timed = frames[before["frame"]:]
        assert len(timed) == measure.STEPS and all(len(frame) == args.batch for frame in timed)
        assert [sum(map(len, frame.values())) for frame in timed] == timing["per_round"]
        measure.save(args.out / "model_replay.json", dict(warm_frames=frames[:before["frame"]], timed_frames=timed,
                     accepted_per_round=[{key: len(tokens)-1 for key, tokens in frame.items()} for frame in timed]))
    measure.save(manifest_path, manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path(measure.DEFAULT_BASE))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--length", type=int, choices=(4096, 8192), required=True)
    parser.add_argument("--batch", type=int, choices=(2, 64), required=True)
    parser.add_argument("--repeat", type=int, choices=(0, 1, 2, 3), required=True)
    args = parser.parse_args()
    args.check = args.batch == 2
    assert args.check == (args.repeat == 0)
    run(args)


if __name__ == "__main__":
    main()
