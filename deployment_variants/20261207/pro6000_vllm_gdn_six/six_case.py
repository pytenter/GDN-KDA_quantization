"""Keep the 32K split-KV experiment fixed while selecting the recurrent precision."""

import argparse
from hashlib import sha256
import os
from pathlib import Path
import sys
from types import SimpleNamespace


HERE = Path(__file__).resolve().parent
sys.path.insert(1, str(HERE.parent / "pro6000_vllm_gdn_target_split"))
import split_case

long_case = split_case.long_case
measure = long_case.stage0_case.run_case.measure


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def precision_probe(precision, strategy):
    """Read existing state views while the smoke run captures its decode graph."""
    import torch

    if precision == "fp":
        from vllm.forward_context import get_forward_context
        from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import QwenGatedDeltaNetAttention

        layer_type = QwenGatedDeltaNetAttention
        original = layer_type._forward_core
        seen = {}

        def native(layer, *args, **kwargs):
            if torch.cuda.is_current_stream_capturing():
                state = layer.kv_cache[1]
                assert state.dtype == torch.float32 and state.is_cuda
                metadata = get_forward_context().attn_metadata[layer.prefix]
                slots = getattr(metadata, "spec_state_indices_tensor", None)
                assert (slots is not None) == (strategy != "A")
                if slots is not None:
                    assert slots.ndim == 2 and slots.shape[-1] == 4
                    assert metadata.num_accepted_tokens is not None
                seen[layer.prefix] = dict(dtype=str(state.dtype), state_shape=list(state.shape),
                                           candidate_slots=None if slots is None else list(slots.shape))
            return original(layer, *args, **kwargs)

        layer_type._forward_core = native

        def collect():
            assert len(seen) == 24, seen
            return dict(implementation="native_vllm_gdn", precision="fp", layers=seen)

        return collect, None

    from leapquant.state import LeapQuantState
    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import QwenGatedDeltaNetAttention

    original = LeapQuantState.decode
    seen = {}
    active_layer = None

    def packed(state, ssm, *args, **kwargs):
        output = original(state, ssm, *args, **kwargs)
        if active_layer is not None:
            views = state.views(ssm)
            assert state.R == 4 and state.L == 16
            assert views["Sq"].dtype == torch.int8
            assert views["Sk"].dtype == views["Sv"].dtype == torch.float32
            assert views["uq"].dtype == torch.float16
            assert all(views[key].untyped_storage().data_ptr() == ssm.untyped_storage().data_ptr()
                       for key in ("Sq", "Sk", "Sv", "uq"))
            seen[active_layer] = dict(rank=state.R, window=state.L, codes=str(views["Sq"].dtype),
                                      scales=str(views["Sk"].dtype), compensation=str(views["uq"].dtype))
        return output

    LeapQuantState.decode = packed

    def collect():
        assert len(seen) == 24, seen
        return dict(implementation="author_leapquant", precision="lq", layers=seen)

    def bind_layers():
        original_core = QwenGatedDeltaNetAttention._forward_core

        def core(layer, *pos, **kwargs):
            nonlocal active_layer
            if not torch.cuda.is_current_stream_capturing():
                return original_core(layer, *pos, **kwargs)
            active_layer = layer.prefix
            try:
                return original_core(layer, *pos, **kwargs)
            finally:
                active_layer = None

        QwenGatedDeltaNetAttention._forward_core = core

    return collect, bind_layers


def run(args):
    os.environ.update(VLLM_USE_V2_MODEL_RUNNER="0", VLLM_ENABLE_V1_MULTIPROCESSING="0",
                      VLLM_PLUGINS="", VLLM_WORKER_MULTIPROC_METHOD="spawn",
                      FLASHINFER_CUDA_ARCH_LIST="12.0a", VLLM_USE_FLASHINFER_SAMPLER="0",
                      HF_HUB_OFFLINE="1", VLLM_GDN_DECODE_KERNEL="triton")
    collect, bind_layers = precision_probe(args.precision, args.strategy) if args.check else (None, None)
    original_run, original_install = measure.run, measure.install_lq
    original_warm = measure.WARM
    original_input_loader = measure.load_inputs

    def run_precision(config):
        config.precision = args.precision
        return original_run(config)

    def guarded_install(*pos, **kwargs):
        assert args.precision == "lq", "The FP arm must use unmodified native recurrence"
        result = original_install(*pos, **kwargs)
        if bind_layers is not None:
            bind_layers()
        return result

    measure.run, measure.install_lq = run_precision, guarded_install
    try:
        if args.strategy == "A":
            measure.load_inputs = long_case.load_inputs
            measure.WARM = 16
            measure.run(SimpleNamespace(model="gdn", length=long_case.LENGTH, strategy="A", precision=args.precision,
                                        batch=args.batch, repeat=args.repeat, base=args.base, out=args.out,
                                        diagnostic=False))
        else:
            split_case.run(SimpleNamespace(
                variant="full_b" if args.strategy == "B" else "shared_refresh_f", backend="split",
                batch=args.batch, repeat=args.repeat, check=args.check, base=args.base, out=args.out))
    finally:
        measure.run, measure.install_lq = original_run, original_install
        measure.WARM, measure.load_inputs = original_warm, original_input_loader

    manifest_path = args.out / "manifest.json"
    manifest = long_case.stage0_case.run_case.read(manifest_path)
    assert (manifest["precision"], manifest["strategy"]) == (args.precision, args.strategy)
    manifest["six_group"] = dict(source_sha256=digest(Path(__file__)), inputs_source_sha256=long_case.source_hash(),
                                 state_dtype="float32" if args.precision == "fp" else "rank4_int8_w16",
                                 target_verifier="native_fa2" if args.strategy == "A" else "grouped_split_kv_16")
    measure.save(manifest_path, manifest)
    if collect is not None:
        measure.save(args.out / "precision_probe.json", collect())


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--precision", required=True, choices=("fp", "lq"))
    cli.add_argument("--strategy", required=True, choices=("A", "B", "F"))
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--base", type=Path, default=Path(measure.DEFAULT_BASE))
    cli.add_argument("--batch", required=True, type=int)
    cli.add_argument("--repeat", required=True, type=int)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    assert args.batch in (2, 32, 44) and 0 <= args.repeat <= 3
    assert not args.check or (args.repeat == 0 and args.batch == 2)
    run(args)


if __name__ == "__main__":
    main()
