"""Run one Ling 4K/8K batch-64 case with the qualified vLLM target paths."""

import argparse
from functools import wraps
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch


HERE = Path(__file__).resolve().parent
BASELINE = HERE.parent / "pro6000_vllm_lq"
sys.path.insert(1, str(BASELINE))
import measure


BATCH = 64
TARGET_LAYERS = {i for i in range(24) if (i + 1) % 4}


def state_probe(precision, strategy):
    """Identify each KDA layer's actual full decode-graph call and cache views."""
    import torch
    from leapquant.state import LeapQuantState
    from vllm.forward_context import get_forward_context
    from vllm.model_executor.models.bailing_moe_v3 import BailingMoeV3KimiDeltaAttention

    layers = {}
    active = None
    spec = strategy != "A"
    width = 4 if spec else 1

    def bind():
        layer_type = BailingMoeV3KimiDeltaAttention
        assert getattr(layer_type, "_experiment_lq_installed", False) == (precision == "lq")
        original = layer_type._forward

        @wraps(original)
        def forward(layer, *pos, **kwargs):
            nonlocal active
            if not torch.cuda.is_current_stream_capturing():
                return original(layer, *pos, **kwargs)
            context = get_forward_context()
            descriptor = context.batch_descriptor
            if descriptor is None or not descriptor.uniform or descriptor.num_reqs != BATCH:
                return original(layer, *pos, **kwargs)
            assert context.cudagraph_runtime_mode.name == "FULL" and descriptor.num_tokens == BATCH * width
            meta = context.attn_metadata[layer.prefix]
            assert meta.num_prefills == 0 and meta.num_actual_tokens == BATCH * width
            backing = layer.kv_cache[1]
            assert backing.dtype == torch.float32 and backing.is_cuda and layer.head_dim == 128
            assert layer.local_num_heads == 16 and layer.safe_gate and layer.lower_bound == -5
            slots = meta.spec_state_indices_tensor
            if spec:
                assert meta.num_decodes == 0 and meta.num_spec_decodes == BATCH
                assert slots is not None and slots.shape == (BATCH, width)
                assert meta.num_accepted_tokens.shape == (BATCH,)
            else:
                assert meta.num_decodes == BATCH and meta.num_spec_decodes == 0 and slots is None
                assert meta.num_accepted_tokens is None and meta.non_spec_state_indices_tensor.shape[0] == BATCH
            assert active is None
            evidence = dict(backing_dtype=str(backing.dtype), backing_shape=list(backing.shape),
                            target_requests=BATCH, active_model_positions=BATCH * width,
                            author_decode_calls=0, whole_slot_dequantize_calls=0,
                            candidate_slots=list(slots.shape) if slots is not None else None)
            active = evidence
            try:
                result = original(layer, *pos, **kwargs)
            finally:
                active = None
            assert evidence["author_decode_calls"] == (width if precision == "lq" else 0), evidence
            assert evidence["whole_slot_dequantize_calls"] == 0, evidence
            layers[layer.prefix] = evidence
            return result

        layer_type._forward = forward

    original_decode = LeapQuantState.decode
    original_dequantize = LeapQuantState.dequantize

    @wraps(original_decode)
    def decode(state, ssm, mixed, a, b, a_log, dt_bias, slots, output):
        result = original_decode(state, ssm, mixed, a, b, a_log, dt_bias, slots, output)
        if active is not None:
            assert precision == "lq" and state.kda and (state.R, state.L, state.K, state.V) == (4, 16, 128, 128)
            assert slots.shape == (BATCH,) and state.hcnt.dtype == torch.int32 and state.Gbuf.dtype == torch.float16
            views = state.views(ssm)
            assert views["Sq"].dtype == torch.int8
            assert views["Sk"].dtype == views["Sv"].dtype == torch.float32
            assert views["uq"].dtype == torch.float16 and views["uq"].shape[-2:] == (4, 256)
            backing = ssm.untyped_storage().data_ptr()
            assert all(views[k].untyped_storage().data_ptr() == backing for k in ("Sq", "Sk", "Sv", "uq"))
            active["author_decode_calls"] += 1
            active.update(rank=state.R, writeback_window=state.L, residual_dtype=str(views["Sq"].dtype),
                          scales_dtype=str(views["Sk"].dtype), rank_factors_dtype=str(views["uq"].dtype),
                          checkpoint_aliases_reserved_slot=True, gate_record_dtype=str(state.Gbuf.dtype),
                          window_counter_dtype=str(state.hcnt.dtype))
        return result

    @wraps(original_dequantize)
    def dequantize(state, *pos, **kwargs):
        if active is not None:
            active["whole_slot_dequantize_calls"] += 1
        return original_dequantize(state, *pos, **kwargs)

    def receipt():
        ids = {int(name.split(".layers.")[1].split(".", 1)[0]) for name in layers}
        assert ids == TARGET_LAYERS, ids
        return dict(precision=precision, verification_width=width, layers=layers,
                    recurrence="author_make_kda_step_and_make_flush" if precision == "lq" else "native_vllm_fp32")

    return bind, receipt, LeapQuantState, decode, dequantize


def run(args):
    os.environ.update(VLLM_USE_V2_MODEL_RUNNER="0", VLLM_ENABLE_V1_MULTIPROCESSING="0",
                      VLLM_PLUGINS="", VLLM_WORKER_MULTIPROC_METHOD="spawn",
                      FLASHINFER_CUDA_ARCH_LIST="12.0a", VLLM_USE_FLASHINFER_SAMPLER="0",
                      HF_HUB_OFFLINE="1", VLLM_USE_BREAKABLE_CUDAGRAPH="0",
                      PRO6000_GDN_SHARED_VERIFY="0", PRO6000_GDN_FUSED_VERIFY="0")
    import torch

    spec = args.strategy != "A"
    width = 4 if spec else 1
    mla = None
    if spec:
        from kda_mla_graph import install_causal_mla_graph

        mla = install_causal_mla_graph()

    before = None
    reset_peak = torch.cuda.reset_peak_memory_stats

    def begin_timed_window(*pos, **kwargs):
        nonlocal before
        if mla is not None and sys._getframe(1).f_globals.get("__name__") == "measure":
            before = mla()
        return reset_peak(*pos, **kwargs)

    bind, state_receipt, state_type, decode, dequantize = state_probe(args.precision, args.strategy)
    install_lq = measure.install_lq

    def install_with_receipt(*pos, **kwargs):
        result = install_lq(*pos, **kwargs)
        bind()
        return result

    if args.precision == "fp":
        bind()
    args.model, args.batch, args.diagnostic = "kda", BATCH, False
    with (patch.object(torch.cuda, "reset_peak_memory_stats", begin_timed_window),
          patch.object(measure, "install_lq", install_with_receipt),
          patch.object(state_type, "decode", decode), patch.object(state_type, "dequantize", dequantize)):
        measure.run(args)

    manifest_path = args.out / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    assert manifest["config"]["kv_cache_memory_bytes"] == 40 * 2**30
    assert len(manifest["inputs"]) == BATCH and all(row["tokens"] == args.length for row in manifest["inputs"].values())
    assert manifest["config"]["compilation_config"]["cudagraph_capture_sizes"] == [BATCH * width]

    timing_path = args.out / "timing.json"
    timing = json.loads(timing_path.read_bytes())
    assert timing["active_rows"] == [[BATCH, BATCH * width, measure.STEPS]]
    assert timing["graph_replays_per_round"] == [1] * measure.STEPS and timing["preemptions"] == 0
    assert (timing["draft_history_start"] is not None) == spec
    if not spec:
        assert timing["committed"] == BATCH * measure.STEPS and timing["per_round"] == [BATCH] * measure.STEPS
    if mla is not None:
        after = mla()
        assert before is not None and after["rounds"] - before["rounds"] == measure.STEPS
        assert after["backend"] == "TRITON_MLA" and BATCH * width in after["query_shapes"]
        assert ".layers.23." in after["target_layer"]
        prefixes = after["first_request_prefixes"]
        assert len(prefixes) == width and prefixes == list(range(prefixes[0], prefixes[0] + width))
        assert prefixes[0] >= args.length
        measure.save(args.out / "target_mla_graph.json", dict(before=before, after=after))
    if args.strategy == "F":
        before_selection, after_selection = timing["selection_before"], timing["selection_after"]
        assert before_selection["budget"] == after_selection["budget"] == 2048
        assert after_selection["refreshes"] > before_selection["refreshes"]
        refresh = after_selection["last_refresh"]
        assert refresh["source"] == "target" and refresh["query_position"] + 1 == refresh["history"]
        assert refresh["selected"] == 1024 and refresh["selected_shape"] == [1, 1024]
        assert refresh["selected_max"] < refresh["history"] - 1024
    else:
        assert timing["selection_before"] is None and timing["selection_after"] is None

    measure.save(args.out / "state_path.json", state_receipt())
    manifest["batch64_case"] = dict(
        source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        target_attention="causal_width4_full_paged_triton_mla" if spec else "native_single_token_triton_mla",
        draft_path={"A": None, "B": "native_full_history_eager", "F": "original_target_guided_indexed_eager"}[args.strategy],
        draft_history_budget=2048 if args.strategy == "F" else None,
        target_history="full", state_receipt="state_path.json",
        target_mla_receipt="target_mla_graph.json" if spec else None,
    )
    measure.save(manifest_path, manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--length", required=True, type=int, choices=(4096, 8192))
    parser.add_argument("--precision", required=True, choices=("fp", "lq"))
    parser.add_argument("--strategy", required=True, choices=("A", "B", "F"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--repeat", required=True, type=int, choices=(1, 2, 3))
    parser.add_argument("--base", type=Path, default=Path(measure.DEFAULT_BASE))
    run(parser.parse_args())


if __name__ == "__main__":
    main()
