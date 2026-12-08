"""Run one isolated latest-path batch 128 timing on the PRO 6000."""

import argparse
from functools import wraps
from hashlib import sha256
import os
from pathlib import Path
import sys
from unittest.mock import patch


SOURCE = Path(__file__).resolve().parent.parent
# The frozen GDN adapter imports its own run_case by module name.
sys.path[:1] = [str(SOURCE), *(str(SOURCE / directory) for directory in (
    "pro6000_batch64", "pro6000_vllm_lq", "pro6000_kda_batched_refresh"))]
from pro6000_gdn_f_capacity import case as capacity


class CapacityRejection(Exception):
    pass


def admission(engine, request_id, args, torch, warm):
    scheduler = engine.engine_core.engine_core.scheduler
    manager = scheduler.kv_cache_manager
    pool = manager.coordinator.block_pool
    cache = scheduler.kv_cache_config
    config = engine.vllm_config
    assert config.cache_config.kv_cache_memory_bytes == args.kv_cache_bytes
    assert not config.cache_config.enable_prefix_caching
    assert scheduler.max_num_running_reqs == args.batch and pool.num_gpu_blocks == cache.num_blocks
    assert len(manager.coordinator.single_type_managers) == len(cache.kv_cache_groups)
    width = 1 if args.strategy == "A" else 4
    assert config.compilation_config.cudagraph_capture_sizes == [args.batch * width]
    free = pool.get_num_free_blocks()
    stages = {}
    stages_tokens = {
        "prefill": args.length,
        "minimum_measured_end": args.length + warm + capacity.STEPS - 1,
        "synchronized_max_commit": args.length + width * (warm + capacity.STEPS + 1),
    }
    for key, length in stages_tokens.items():
        blocks = manager.coordinator.get_num_blocks_to_allocate(
            request_id=request_id, num_tokens=length,
            new_computed_blocks=tuple(() for _ in cache.kv_cache_groups),
            num_encoder_tokens=0, total_computed_tokens=0, num_local_computed_tokens=0,
            num_tokens_main_model=length, apply_admission_cap=False,
        )
        stages[key] = dict(tokens=length, blocks_per_request=blocks, total_blocks=blocks*args.batch)
    # Only the minimum is used as a rejection criterion. The full-bound estimate
    # does not take variable warmup progress or the live acceptance trace as input.
    return dict(model=args.model, precision=args.precision, strategy=args.strategy,
                length=args.length, batch=args.batch, free_blocks=free,
                unavailable_blocks=cache.num_blocks-free, blocks=stages,
                explicit_cache_bytes=args.kv_cache_bytes, memory=capacity.gpu_snapshot(torch),
                **capacity.pool_layout(cache))


def run(args):
    os.environ.update(VLLM_USE_V2_MODEL_RUNNER="0", VLLM_ENABLE_V1_MULTIPROCESSING="0",
                      VLLM_PLUGINS="", VLLM_WORKER_MULTIPROC_METHOD="spawn",
                      FLASHINFER_CUDA_ARCH_LIST="12.0a", VLLM_USE_FLASHINFER_SAMPLER="0",
                      VLLM_USE_BREAKABLE_CUDAGRAPH="0", HF_HUB_OFFLINE="1")
    import torch
    import measure
    from vllm.v1.engine import core
    from vllm.v1.engine.llm_engine import LLMEngine

    native_save = measure.save
    native_plan = core.get_kv_cache_configs
    native_add = LLMEngine.add_request
    admitted = False

    @wraps(native_save)
    def save(path, content):
        if path == args.out / "manifest.json":
            # Frozen measure.run passes the same dict to EngineArgs after saving it.
            content["config"]["kv_cache_memory_bytes"] = args.kv_cache_bytes
            content["batch128"] = dict(
                explicit_cache_bytes=args.kv_cache_bytes,
                runner_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
        native_save(path, content)

    @wraps(native_plan)
    def plan(config, specs, available_memory):
        caches = native_plan(config, specs, available_memory)
        [cache] = caches
        native_save(args.out / "capacity_plan.json", dict(
            stage="before_backing_allocation_and_final_graph_capture",
            budget_bytes=available_memory[0],
            graph_capture_sizes=config.compilation_config.cudagraph_capture_sizes,
            memory=capacity.gpu_snapshot(torch), **capacity.pool_layout(cache)))
        return caches

    @wraps(native_add)
    def add(engine, request_id, *pos, **kw):
        nonlocal admitted
        if not admitted:
            receipt = admission(engine, request_id, args, torch, measure.WARM)
            native_save(args.out / "capacity_admission.json", receipt)
            minimum = receipt["blocks"]["minimum_measured_end"]["total_blocks"]
            if minimum > receipt["free_blocks"]:
                raise CapacityRejection(f"needs at least {minimum} scheduler blocks, has {receipt['free_blocks']}")
            admitted = True
        return native_add(engine, request_id, *pos, **kw)

    with (patch.object(measure, "save", save), patch.object(core, "get_kv_cache_configs", plan),
          patch.object(LLMEngine, "add_request", add)):
        if args.model == "gdn":
            import gdn_case

            with patch.object(gdn_case, "BATCH", args.batch):
                gdn_case.run(args)
        else:
            import kda_case

            with patch.object(kda_case, "BATCH", args.batch):
                if args.strategy == "F":
                    import batch_case

                    args.arm, args.mode = "batched", "formal"
                    batch_case.run(args)
                else:
                    kda_case.run(args)
    if not admitted:
        raise RuntimeError("No real scheduler admission was observed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=capacity.BASE)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", choices=("gdn", "kda"), required=True)
    parser.add_argument("--strategy", choices=("A", "B", "F"), required=True)
    parser.add_argument("--precision", choices=("fp", "lq"), required=True)
    parser.add_argument("--length", type=int, choices=capacity.LENGTHS, required=True)
    parser.add_argument("--batch", type=int, choices=(128,), required=True)
    parser.add_argument("--repeat", type=int, required=True)
    parser.add_argument("--kv-cache-bytes", type=int, required=True)
    try:
        run(parser.parse_args())
    except CapacityRejection as e:
        print(f"CAPACITY_BLOCK_POOL {e}", flush=True)
        raise SystemExit(capacity.POOL_TOO_SMALL) from e


if __name__ == "__main__":
    main()
