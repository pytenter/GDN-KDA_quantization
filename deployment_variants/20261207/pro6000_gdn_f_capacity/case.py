"""Measure one true-batch sample of the frozen GDN F2048 path."""

import argparse
from array import array
from functools import wraps
from hashlib import sha256
import json
import os
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
BASE = Path(os.environ.get("PRO6000_ASSETS", "/srv/pro6000-assets"))
LENGTHS = (4096, 8192)
CHAT_SUFFIX = (248046, 198, 248045, 74455, 198, 248068, 271, 248069, 271)
UUID = "77ced253-a332-7481-b0a0-75d3237bf389"
STEPS = 64
WARM = 16
WIDTH = 4
POOL_TOO_SMALL = 42


def read(path):
    return json.loads(path.read_bytes())


def save(path, content):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(content, indent=2, allow_nan=False) + chr(10))
    tmp.replace(path)


def load_inputs(base, model, length, batch):
    if model != "gdn" or length not in LENGTHS or batch < 1:
        raise ValueError("Expected the frozen GDN 4K or 8K fixture")
    book_path = base / "assets/prompts.json"
    raw = book_path.read_bytes()
    book = json.loads(raw)
    ordered = book["ordered"]
    if not ordered or len(set(ordered)) != len(ordered):
        raise ValueError("Frozen source identities are empty or nonunique")
    ids, manifest = {}, {}
    for i in range(batch):
        case = ordered[i % len(ordered)]
        copy = i // len(ordered)
        request = case if copy == 0 else f"{case}__repeat{copy}"
        data = (book_path.parent / "tokens" / f"{case}.{length}.u32").read_bytes()
        record = book["inputs"][case]["inputs"][str(length)]
        digest = sha256(data).hexdigest()
        ids_array = array("I")
        ids_array.frombytes(data)
        if record["n"] != length or len(ids_array) != length or digest != record["sha256"]:
            raise ValueError(f"Frozen fixture changed: {case}.{length}")
        if tuple(ids_array[-len(CHAT_SUFFIX):]) != CHAT_SUFFIX:
            raise ValueError(f"Unexpected frozen closing template: {case}.{length}")
        ids[request] = ids_array
        manifest[request] = dict(tokens=length, sha256=digest, source_id=case, copy=copy)
    return ids, manifest, sha256(raw).hexdigest()


def gpu_snapshot(torch):
    free, total = torch.cuda.mem_get_info()
    return dict(free_bytes=free, total_bytes=total,
                allocated_bytes=torch.cuda.memory_allocated(),
                reserved_bytes=torch.cuda.memory_reserved())


def pool_layout(cache):
    groups = cache.kv_cache_groups
    tensors = cache.kv_cache_tensors
    if any(g.host_resident for g in groups) or any(t.host_resident for t in tensors):
        raise RuntimeError("Unexpected host-resident KV cache")
    # This vLLM allocator overlays every KVCacheTensor descriptor on the
    # same allocation. A descriptor's size is the entire backing size.
    sizes = {tensor.size for tensor in tensors}
    if len(sizes) != 1:
        raise RuntimeError("Expected one shared device KV backing allocation")
    physical = sizes.pop()
    bytes_per_block, residue = divmod(physical, cache.num_blocks)
    if residue or not bytes_per_block:
        raise RuntimeError("KV backing storage does not tile uniform device blocks")
    return dict(
        capacity_block_count=cache.num_blocks,
        kv_backing_allocations=1,
        aliased_tensor_descriptors=len(tensors),
        physical_kv_pool_bytes=physical,
        physical_kv_bytes_per_block=bytes_per_block,
        groups=[dict(type=type(g.kv_cache_spec).__name__, block_size=g.kv_cache_spec.block_size,
                     layers=len(g.layer_names), page_size_bytes=g.kv_cache_spec.page_size_bytes,
                     speculative_blocks=getattr(g.kv_cache_spec, "num_speculative_blocks", 0))
                for g in groups],
    )


def live_aux_state(torch, blocks):
    from leapquant.state import _STATES

    states = [state for state in _STATES.values() if not state.kda and state.NS == blocks]
    storages = {}
    for state in states:
        for name in ("Kbuf", "Ubuf", "Wbuf", "Pbuf", "Gbuf", "hcnt", "_gdn_shared_anchors"):
            value = getattr(state, name)
            assert value.is_cuda and (value.shape[0] == blocks)
            if name in ("Kbuf", "Ubuf"):
                assert value.dtype == torch.bfloat16
            storage = value.untyped_storage()
            storages[storage.data_ptr()] = storage.nbytes()
    # Several different GDN layer prefixes intentionally share an identical
    # view over the device's KV buffer. Each view owns one physical W16 pool.
    bytes_per_block, residue = divmod(sum(storages.values()), blocks)
    if residue:
        raise RuntimeError("W16 live buffer storage does not tile uniform device blocks")
    return dict(live_w16_physical_states=len(states),
                live_w16_storages=len(storages),
                live_w16_aux_bytes_per_block=bytes_per_block if storages else None)


def kv_capacity(engine, request_id, args, torch):
    scheduler = engine.engine_core.engine_core.scheduler
    manager = scheduler.kv_cache_manager
    cache = scheduler.kv_cache_config
    coordinator = manager.coordinator
    pool = coordinator.block_pool
    cache_config = engine.vllm_config.cache_config
    if cache_config.kv_cache_memory_bytes != args.kv_cache_bytes:
        raise RuntimeError("Actual engine did not load the requested KV allocator budget")
    blocks = cache.num_blocks
    if blocks != pool.num_gpu_blocks:
        raise RuntimeError("Engine and scheduler disagree about the device block pool")
    live = pool.get_num_free_blocks()
    if args.batch > scheduler.max_num_running_reqs:
        raise RuntimeError("Engine concurrency was silently capped below the requested true batch")
    groups = cache.kv_cache_groups
    if len(coordinator.single_type_managers) != len(groups):
        raise RuntimeError("One manager is required per KV cache group")
    steps = []
    for name, length in (
            ("prefill_complete", args.length),
            # Each full verification round commits at least one target token.
            # This omits speculative lookahead and all extra committed tokens.
            ("minimum_last_measured_verify", args.length + WARM + STEPS - 1)):
        empty = tuple(() for _ in groups)
        per_request = coordinator.get_num_blocks_to_allocate(
            request_id=request_id, num_tokens=length, new_computed_blocks=empty,
            num_encoder_tokens=0, total_computed_tokens=0, num_local_computed_tokens=0,
            num_tokens_main_model=length, apply_admission_cap=False,
        )
        steps.append(dict(stage=name, tokens=length, per_request_blocks=per_request,
                          batch_lower_bound_blocks=per_request * args.batch))
    aux = (live_aux_state(torch, blocks) if args.precision == "lq" else
           dict(live_w16_physical_states=0, live_w16_storages=0, live_w16_aux_bytes_per_block=0))
    required = max(stage["batch_lower_bound_blocks"] for stage in steps)
    return dict(
        origin="live initialized vLLM engine / exact scheduler allocation predictor",
        requested_batch=args.batch, requested_context=args.length,
        free_blocks_before_prefill=live, unavailable_blocks=blocks-live,
        cache_mode=cache_config.mamba_cache_mode,
        prefix_caching=cache_config.enable_prefix_caching,
        graph_captured=engine.vllm_config.compilation_config.cudagraph_capture_sizes,
        required_lower_bound_blocks=required,
        currently_possible_by_block_count=required <= live,
        explicit_kv_cache_memory_bytes=args.kv_cache_bytes,
        stages=steps,
        memory=gpu_snapshot(torch),
        **pool_layout(cache), **aux,
    )


def observe_precision(precision, batch, six_case, torch):
    if precision == "fp":
        return six_case.precision_probe("fp", "F")

    import gdn_shared_verify
    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import QwenGatedDeltaNetAttention

    original = gdn_shared_verify.verify_shared
    layers = {}
    state_ids = set()
    active = None

    @wraps(original)
    def shared(state, checkpoint, mixed, a, b, a_log, dt_bias, indices, offsets, accepted):
        if torch.cuda.is_current_stream_capturing():
            if active is None:
                raise RuntimeError("Shared W16 graph call did not bind a GDN layer")
            assert not gdn_shared_verify._FUSED_VERIFY
            assert list(indices.shape) == [batch, WIDTH] and offsets.numel() == batch + 1
            views = state.views(checkpoint)
            assert (state.R, state.L) == (4, 16)
            assert views["Sq"].dtype == torch.int8 and views["uq"].dtype == torch.float16
            assert views["Sk"].dtype == views["Sv"].dtype == torch.float32
            state_ids.add(id(state))
            layers[active] = dict(
                rank=state.R, window=state.L, codes=str(views["Sq"].dtype),
                scales=str(views["Sk"].dtype), compensation=str(views["uq"].dtype),
                candidate_slots=list(indices.shape),
            )
        return original(state, checkpoint, mixed, a, b, a_log, dt_bias, indices, offsets, accepted)

    gdn_shared_verify.verify_shared = shared

    def bind_layers():
        original_core = QwenGatedDeltaNetAttention._forward_core

        @wraps(original_core)
        def trace(layer, *args, **kwargs):
            nonlocal active
            if not torch.cuda.is_current_stream_capturing():
                return original_core(layer, *args, **kwargs)
            active = layer.prefix
            try:
                return original_core(layer, *args, **kwargs)
            finally:
                active = None

        QwenGatedDeltaNetAttention._forward_core = trace

    def collect():
        assert len(layers) == 24, layers
        return dict(implementation="author_leapquant_shared_w16", precision="lq",
                    layers=layers, aliased_w16_physical_states=len(state_ids))

    return collect, bind_layers


def run(args):
    os.environ.update(VLLM_USE_V2_MODEL_RUNNER="0", VLLM_ENABLE_V1_MULTIPROCESSING="0", VLLM_PLUGINS="",
                      FLASHINFER_CUDA_ARCH_LIST="12.0a", VLLM_USE_FLASHINFER_SAMPLER="0",
                      HF_HUB_OFFLINE="1", VLLM_GDN_DECODE_KERNEL="triton",
                      PRO6000_GDN_SHARED_VERIFY="1" if args.precision == "lq" else "0",
                      PRO6000_GDN_FUSED_VERIFY="0")
    sys.path.insert(1, str(HERE.parent / "pro6000_vllm_gdn_six"))
    import six_case
    import torch
    from vllm.v1.engine import core as engine_core
    from vllm.v1.engine.llm_engine import LLMEngine

    if torch.cuda.device_count() != 1:
        raise RuntimeError("Capacity experiment requires one visible PRO 6000")
    properties = torch.cuda.get_device_properties(0)
    if str(properties.uuid).lower().removeprefix("gpu-") != UUID or (properties.major, properties.minor) != (12, 0):
        raise RuntimeError("Capacity experiment requires the exact previous PRO 6000")
    six_case.long_case.LENGTH = args.length
    six_case.long_case.load_inputs = load_inputs
    assert six_case.measure.STEPS == STEPS
    collect_precision, bind_precision = observe_precision(args.precision, args.batch, six_case, torch)

    source_hash = sha256(Path(__file__).read_bytes()).hexdigest()
    base_add = LLMEngine.add_request
    base_save = six_case.measure.save
    base_install = six_case.measure.install_lq
    base_plan = engine_core.get_kv_cache_configs
    first = True  # Engine/capture initialization precedes the first admission.

    @wraps(base_plan)
    def plan(config, specs, available_memory):
        caches = base_plan(config, specs, available_memory)
        [cache] = caches
        save(args.out / "capacity_plan.json", dict(
            stage="profiled allocation plan before persistent backing allocation and final capture",
            requested_batch=args.batch, requested_context=args.length,
            budget_bytes=available_memory[0], allocated=False,
            graph_capture_sizes=config.compilation_config.cudagraph_capture_sizes,
            explicit_kv_cache_memory_bytes=config.cache_config.kv_cache_memory_bytes,
            memory=gpu_snapshot(torch), **pool_layout(cache)))
        return caches

    @wraps(base_add)
    def checked_add(engine, request_id, *pos, **kwargs):
        nonlocal first
        if first:
            first = False
            capacity = kv_capacity(engine, request_id, args, torch)
            save(args.out / "capacity_admission.json", capacity)
            if capacity["prefix_caching"] or capacity["cache_mode"] != "none":
                raise RuntimeError("This admission bound requires the frozen no-prefix-cache protocol")
            if not capacity["currently_possible_by_block_count"]:
                print(f"CAPACITY_BLOCK_POOL requested={args.batch} "
                      f"required_at_least={capacity['required_lower_bound_blocks']} "
                      f"actual_free={capacity['free_blocks_before_prefill']}", flush=True)
                raise SystemExit(POOL_TOO_SMALL)
            precision = collect_precision()
            if args.precision == "lq":
                assert precision["aliased_w16_physical_states"] == capacity["live_w16_physical_states"]
            save(args.out / "state_graph_capture.json", precision)
        return base_add(engine, request_id, *pos, **kwargs)

    @wraps(base_install)
    def install_precision_probe(*pos, **kwargs):
        result = base_install(*pos, **kwargs)
        bind_precision()
        return result

    def save_with_capacity(path, content):
        if path == args.out / "manifest.json" and "f_capacity" not in content:
            content["f_capacity"] = dict(source_sha256=source_hash, length=args.length,
                                         requested_batch=args.batch, warm_min=WARM,
                                         recurrent_path="shared_w16" if args.precision == "lq" else "native_fp32",
                                         explicit_kv_cache_memory_bytes=args.kv_cache_bytes)
            if args.kv_cache_bytes is not None:
                # The frozen measure runner reuses this config after writing the manifest.
                content["config"]["kv_cache_memory_bytes"] = args.kv_cache_bytes
        base_save(path, content)

    LLMEngine.add_request, six_case.measure.save = checked_add, save_with_capacity
    engine_core.get_kv_cache_configs = plan
    if bind_precision is not None:
        six_case.measure.install_lq = install_precision_probe
    args.strategy, args.check = "F", False
    try:
        six_case.run(args)
    finally:
        LLMEngine.add_request, six_case.measure.save = base_add, base_save
        engine_core.get_kv_cache_configs = base_plan
        six_case.measure.install_lq = base_install
    if first:
        raise RuntimeError("No actual request was admitted")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--length", type=int, choices=LENGTHS, required=True)
    parser.add_argument("--batch", type=int, choices=(2, 128, 256), required=True)
    parser.add_argument("--precision", choices=("fp", "lq"))
    parser.add_argument("--repeat", type=int, choices=(0, 1, 2, 3))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--kv-cache-bytes", type=int)
    parser.add_argument("--audit-assets", action="store_true")
    args = parser.parse_args()
    if args.audit_assets:
        _, manifest, digest = load_inputs(args.base, "gdn", args.length, args.batch)
        print(json.dumps(dict(book_sha256=digest, total=len(manifest),
                              unique=len({v["source_id"] for v in manifest.values()}),
                              ordered_input_sha256=sha256(json.dumps(manifest).encode()).hexdigest())))
        return
    if args.precision is None or args.repeat is None or args.out is None:
        parser.error("real runs require --precision, --repeat and --out")
    if args.kv_cache_bytes is not None and args.kv_cache_bytes <= 0:
        parser.error("--kv-cache-bytes must be positive")
    run(args)


if __name__ == "__main__":
    main()
