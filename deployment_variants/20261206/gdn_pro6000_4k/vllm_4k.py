"""Measure full-model ordinary decode through the LeapQuant author's vLLM plugin."""
from array import array
from collections import Counter
from hashlib import sha256
from pathlib import Path
import argparse
import json
import os
import time


def save(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    temporary.replace(path)


def main():
    parse = argparse.ArgumentParser()
    parse.add_argument("root", type=Path)
    parse.add_argument("out", type=Path)
    parse.add_argument("--precision", choices=["fp","lq"], required=True)
    parse.add_argument("--batches", type=int, nargs="+", required=True)
    parse.add_argument("--repeat", type=int, required=True)
    parse.add_argument("--steps", type=int, default=64)
    parse.add_argument("--qualification", action="store_true")
    parse.add_argument("--fixture-index", type=int, default=0)
    args = parse.parse_args()
    out = args.out
    out.mkdir()
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ["VLLM_PLUGINS"] = "leapquant" if args.precision == "lq" else ""
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    os.environ["HF_HUB_OFFLINE"] = "1"
    # CUDA 12.8 accepts the exact SM120a target, while FlashInfer's automatic
    # SM12.x detection in this release defaults to a CUDA >=12.9 target.
    os.environ["FLASHINFER_CUDA_ARCH_LIST"] = "12.0a"
    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"

    import torch
    import triton
    import vllm
    from vllm import EngineArgs, SamplingParams
    from vllm.sampling_params import RequestOutputKind
    from vllm.v1.engine.llm_engine import LLMEngine

    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (12,0)
    props = torch.cuda.get_device_properties(0)
    assert props.name == "NVIDIA RTX PRO 6000 Blackwell Server Edition"
    assert vllm.__version__ == "0.30.0"
    # The published default launches with 211,712 bytes of shared memory.
    # Retain its quantization math but reduce the SM120 pipeline footprint.
    tuning = None
    if args.precision == "lq":
        from leapquant import kernels as lk
        step, flush = lk.make_gdn_step, lk.make_flush
        tuning = dict(step=dict(NSTAGE=2, NCG=1, NNW=2), flush=dict(NCG=1))
        def step_sm120(*arg, **kw):
            return step(*arg, **dict(kw, **tuning["step"]))
        def flush_sm120(*arg, **kw):
            return flush(*arg, **dict(kw, **tuning["flush"]))
        lk.make_gdn_step = step_sm120
        lk.make_flush = flush_sm120
    assert args.steps % 16 == 0
    cfg = dict(model=str(args.root/"assets/Qwen3.5-9B"),tensor_parallel_size=1,
               dtype="bfloat16",kv_cache_dtype="auto", mamba_ssm_cache_dtype="float32",
               gpu_memory_utilization=0.88,max_num_seqs=max(args.batches),max_model_len=4352,
               max_num_batched_tokens=8192,enable_prefix_caching=False,enable_chunked_prefill=True,
               language_model_only=True,async_scheduling=False,disable_log_stats=True,
               enable_flashinfer_autotune=False,
               compilation_config=dict(cudagraph_mode="FULL_DECODE_ONLY",
                                       cudagraph_capture_sizes=sorted(args.batches)))
    save(out/"manifest.json",dict(precision=args.precision,gpu=props.name,uuid=str(props.uuid),
         cuda=torch.version.cuda,torch=torch.__version__,triton=triton.__version__,vllm=vllm.__version__,
         schema="4K decode only",sizes=args.batches,repeat=args.repeat,config=cfg,steps=args.steps,
         plugin_commit="cd137e74928ce7284aef087233a390360d3ff073",driver_power_limit_watts=600,
         flashinfer_arch="12.0a", sampler="native PyTorch greedy", flashinfer_autotune=False,
         leapquant_sm120_tuning=tuning))
    engine = LLMEngine.from_engine_args(EngineArgs(**cfg))
    core = engine.engine_core.engine_core
    scheduler = core.scheduler
    schedule = scheduler.schedule
    tracking = False
    batches = Counter()
    replay_count = 0
    preemptions = 0
    replay = torch.cuda.CUDAGraph.replay

    def schedule_tracked(*pos, **kw):
        nonlocal preemptions
        scheduled = schedule(*pos, **kw)
        if tracking:
            rows = scheduled.num_scheduled_tokens
            batches[(len(rows),sum(rows.values()))] += 1
            preemptions += len(getattr(scheduled,"preempted_req_ids",None) or ())
        return scheduled

    def replay_tracked(graph, *pos, **kw):
        nonlocal replay_count
        if tracking:
            replay_count += 1
        return replay(graph,*pos,**kw)

    scheduler.schedule = schedule_tracked
    torch.cuda.CUDAGraph.replay = replay_tracked
    frozen = json.loads((args.root/"assets/prompts.json").read_text())

    def inspect_layers(model):
        from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import QwenGatedDeltaNetAttention
        found=[]
        for module in model.modules():
            if not isinstance(module,QwenGatedDeltaNetAttention):
                continue
            temporal = module.kv_cache[1]
            assert temporal.dtype == torch.float32
            packed = getattr(module,"_leapquant",None)
            assert (packed is not None) == (args.precision == "lq")
            entry=dict(layer=module.prefix,backing_shape=list(temporal.shape),
                       backing_dtype=str(temporal.dtype),packed_recurrent_decode=module.enable_packed_recurrent_decode)
            assert entry["packed_recurrent_decode"]
            if packed is not None:
                assert (packed.R,packed.L)==(4,16)
                views = packed.views(temporal)
                assert views["Sq"].dtype==torch.int8 and views["uq"].dtype==torch.float16
                assert views["Sk"].dtype==views["Sv"].dtype==torch.float32
                assert views["Sq"].untyped_storage().data_ptr()==temporal.untyped_storage().data_ptr()
                c = packed.hcnt[:,0]
                entry.update(checkpoint=dict(int8=list(views["Sq"].shape),fp16_compensation=list(views["uq"].shape),
                             scale_fp32=list(views["Sk"].shape),aliases_backing=True,window=packed.L,rank=packed.R),
                             clock_nonzero=c.nonzero().flatten().cpu().tolist(),
                             clock_values=c[c!=0].cpu().tolist())
            found.append(entry)
        assert len(found)==24
        return found

    def add_requests(size):
        case_ids = frozen["ordered"][args.fixture_index:args.fixture_index+size]
        pending = {}
        for i,case in enumerate(case_ids,args.fixture_index):
            receipt = frozen["inputs"][case]["inputs"]["4096"]
            raw = (args.root/"assets/tokens"/f"{case}.4096.u32").read_bytes()
            assert receipt["sha256"]==sha256(raw).hexdigest() and len(raw)==4*4096
            ids = list(array("I",raw))
            if args.qualification and i == 1:
                ids = ids[:4000] + ids[4017:]
            pending[case] = []
            engine.add_request(case,{"prompt_token_ids":ids},SamplingParams(
                temperature=0,top_k=1,top_p=1,seed=1,max_tokens=240,
                ignore_eos=True,detokenize=False,output_kind=RequestOutputKind.DELTA))
        return pending

    def collect(pending):
        batch = engine.step()
        emitted = 0
        for request in batch:
            tokens = request.outputs[0].token_ids
            pending[request.request_id].extend(tokens)
            emitted += len(tokens)
        return emitted

    try:
        for size in args.batches:
            print(f"START {args.precision} batch={size}",flush=True)
            pending = add_requests(size)
            while min(map(len,pending.values())) < 8:
                if not engine.has_unfinished_requests():
                    raise RuntimeError("A request stopped during prefill")
                collect(pending)
            starts={case:len(tokens) for case,tokens in pending.items()}
            assert max(starts.values()) + args.steps < 240, starts
            if args.qualification:
                save(out/f"state-b{size}-before.json",engine.apply_model(inspect_layers))
            batches.clear()
            preemptions=replay_count=0
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            tracking=True
            t0=time.perf_counter()
            committed=0
            for _ in range(args.steps):
                committed += collect(pending)
            torch.cuda.synchronize()
            elapsed=time.perf_counter()-t0
            tracking=False
            assert batches=={(size,size):args.steps} and committed==size*args.steps and preemptions==0
            assert replay_count>=args.steps
            reveals = {case:dict(start_token=starts[case],end_token=len(tokens),
                        measured_hash=sha256(array("I",tokens[starts[case]:]).tobytes()).hexdigest())
                       for case,tokens in pending.items()}
            assert all(row["end_token"]-row["start_token"]==args.steps for row in reveals.values())
            result=dict(precision=args.precision,batch=size,repeat=args.repeat,steps=args.steps,
                        seconds=elapsed,committed=committed,tokens_per_second=committed/elapsed,
                        contexts=[4096+min(starts.values()),4096+max(starts.values())+args.steps-1],
                        preemptions=preemptions,replays=replay_count,
                        active_rows=[dict(requests=n,scheduled_tokens=k,steps=v) for (n,k),v in batches.items()],
                        max_allocated=torch.cuda.max_memory_allocated(),max_reserved=torch.cuda.max_memory_reserved(),
                        requests=reveals,qualification=args.qualification)
            if args.qualification:
                result["greedy_trace"] = pending
                save(out/f"state-b{size}-after.json",engine.apply_model(inspect_layers))
            save(out/f"b{size}.json",result)
            print(f"DONE {args.precision} batch={size} {committed/elapsed:.3f} tok/s",flush=True)
            engine.abort_request(list(pending))
            while engine.has_unfinished_requests():
                engine.step()
    finally:
        torch.cuda.CUDAGraph.replay = replay


if __name__=="__main__":
    main()
