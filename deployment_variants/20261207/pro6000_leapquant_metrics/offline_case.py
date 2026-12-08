"""Offline queue throughput with the qualified vLLM target and draft paths."""

import argparse
from array import array
from collections import Counter
from contextlib import ExitStack
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter
from unittest.mock import patch


HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent
sys.path[1:1] = [str(SOURCE), *(str(SOURCE/name) for name in (
    "pro6000_batch64", "pro6000_vllm_lq", "pro6000_vllm_lq_fast_f", "pro6000_vllm_lq_fast_f_stage0",
    "pro6000_vllm_gdn_target_split", "pro6000_kda_stage0_profile", "pro6000_kda_f_optimized",
    "pro6000_kda_batched_refresh", "pro6000_vllm_gdn_six"))]
from pro6000_gdn_f_capacity import case as capacity
import measure


def workload(base, model, count):
    lengths = json.loads((HERE/"offline_lengths.json").read_bytes())
    caps = [r["fixed_output_tokens"] for r in lengths["rows"]]
    loader = capacity.load_inputs if model == "gdn" else measure.load_inputs
    pool = {n: loader(base, model, n, count) for n in (4096,8192)}
    assert list(pool[4096][0]) == list(pool[8192][0]) and pool[4096][2] == pool[8192][2]
    prompts, meta = {}, {}
    for i,rid in enumerate(pool[4096][0]):
        length = (4096,8192)[i%2]
        tokens, records, _ = pool[length]
        prompts[rid] = tokens[rid].tolist()
        meta[rid] = dict(records[rid], max_new_tokens=caps[i%len(caps)],
                         output_length_source=lengths["rows"][i%len(caps)]["source_prompt_id"])
    return prompts, meta, pool[4096][2]


def install_paths(args, stack):
    import torch

    spec = args.strategy != "A"
    target, draft, audit = None, None, None
    if args.model == "gdn":
        if spec:
            from target_adapter import install

            target = install(args.batch)
        if args.strategy == "F":
            import fast_rift
            import rift_vllm
            import stage0_adapter
            from refresh_one_scan import rank_remote

            initial = rift_vllm.rank_remote
            calls = Counter()

            def rank(query, positions, cache, table, history, scale):
                if query.shape[0] == 64:
                    calls["prefill"] += 1
                    return initial(query, positions, cache, table, history, scale)
                calls["one_scan"] += 1
                return rank_remote(query, positions, cache, table, history, scale)

            stack.enter_context(patch.object(rift_vllm, "rank_remote", rank))
            draft = stage0_adapter.install_target_guided("gdn", 2048)
            audit = calls
        import six_case

        collect, bind = (capacity.observe_precision("lq", args.batch, six_case, torch)
                         if spec and args.precision == "lq" else
                         six_case.precision_probe(args.precision, args.strategy))
        if args.precision == "lq":
            measure.install_lq(args.model, args.batch, args.strategy, False)
            bind()
    else:
        import kda_case

        if spec:
            from kda_mla_graph import install_causal_mla_graph

            target = install_causal_mla_graph()
        if args.strategy == "F":
            import batched_refresh
            import sampled_stage0
            from fast_rift import install_target_guided

            audit = stack.enter_context(batched_refresh.install(shadow=False))
            stack.enter_context(sampled_stage0.install(shadow=False))
            draft = install_target_guided("kda", 2048)
        stack.enter_context(patch.object(kda_case, "BATCH", args.batch))
        bind, collect, state_type, decode, dequantize = kda_case.state_probe(args.precision, args.strategy)
        if args.precision == "lq":
            measure.install_lq(args.model, args.batch, args.strategy, False)
        stack.enter_context(patch.object(state_type, "decode", decode))
        stack.enter_context(patch.object(state_type, "dequantize", dequantize))
        bind()
    return target, draft, audit, collect


def configuration(args):
    model = (args.base/"assets/Qwen3.5-9B" if args.model == "gdn" else
             measure.ling_assets(args.base)/"Ling-3.0-tiny")
    spec = args.strategy != "A"
    cfg = dict(model=str(model), tensor_parallel_size=1, dtype="bfloat16", kv_cache_dtype="auto",
               mamba_ssm_cache_dtype="float32", trust_remote_code=args.model=="kda",
               gpu_memory_utilization=0.88, max_num_seqs=args.batch, max_model_len=9216,
               max_num_batched_tokens=8192, enable_prefix_caching=False, enable_chunked_prefill=True,
               language_model_only=True, async_scheduling=False, disable_log_stats=True,
               enable_flashinfer_autotune=False, kv_cache_memory_bytes=(52 if args.model=="gdn" else 40)*2**30,
               compilation_config=dict(cudagraph_mode="FULL_DECODE_ONLY",
                                       cudagraph_capture_sizes=[args.batch*(4 if spec else 1)]))
    if args.model=="kda":
        cfg["moe_backend"]="triton"
    if spec:
        cfg["speculative_config"]=dict(method="mtp",num_speculative_tokens=3)
        if args.model=="kda":
            cfg["speculative_config"]["model"]=str(measure.ling_assets(args.base)/"Ling-MTP-verified")
    return cfg


def queue(engine, prompts, input_meta, label, routes):
    import torch
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind

    target, draft, audit, _ = routes
    scheduler = engine.engine_core.engine_core.scheduler
    old_schedule, old_replay = scheduler.schedule, torch.cuda.CUDAGraph.replay
    active, packets = Counter(), {}
    replays, preemptions, steps = 0, 0, 0
    ids = {f"{label}/{key}":key for key in prompts}
    outputs = {key:[] for key in prompts}

    def schedule(*args, **kwargs):
        nonlocal preemptions
        row = old_schedule(*args, **kwargs)
        active[len(row.num_scheduled_tokens)] += 1
        preemptions += len(getattr(row,"preempted_req_ids",None) or ())
        return row

    def replay(graph, *args, **kwargs):
        nonlocal replays
        replays += 1
        return old_replay(graph,*args,**kwargs)

    before_target = target() if target else None
    before_draft = draft() if draft else None
    before_rank = {k:v for k,v in audit.items() if type(v) is int} if audit is not None else {}
    def step():
        nonlocal steps
        responses = engine.step()
        now = perf_counter() - started
        steps += 1
        for response in responses:
            key = ids[response.request_id]
            o = response.outputs[0]
            if o.token_ids and key not in packets:
                packets[key]=dict(ttft_seconds=now)
            outputs[key].extend(o.token_ids)
            if response.finished:
                packets[key].update(seconds=now, finish_reason=o.finish_reason)

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    print("QUEUE_START", label, flush=True)
    groups = [[k for k in prompts if input_meta[k]["tokens"]==n] for n in (4096,8192)]
    with patch.object(scheduler,"schedule",schedule), patch.object(torch.cuda.CUDAGraph,"replay",replay):
        started = perf_counter()
        for keys in groups:
            for key in keys:
                engine.add_request(f"{label}/{key}", {"prompt_token_ids":prompts[key]}, SamplingParams(
                    temperature=0, top_k=1, top_p=1, seed=1,
                    max_tokens=input_meta[key]["max_new_tokens"], ignore_eos=True, detokenize=False,
                    output_kind=RequestOutputKind.DELTA))
            # Give every request's first prompt pass the qualified draft-side
            # initial selection path before enabling speculative verification.
            if target is not None:
                with patch.object(scheduler, "update_draft_token_ids", lambda *a, **kw: None):
                    while any(not outputs[k] for k in keys):
                        assert engine.has_unfinished_requests()
                        step()
            while engine.has_unfinished_requests():
                step()
        torch.cuda.synchronize()
        elapsed = perf_counter() - started
    print("QUEUE_DONE", label, round(elapsed,3), flush=True)
    post_target = target() if target else None
    post_draft = draft() if draft else None
    rank = {k:v-before_rank.get(k,0) for k,v in audit.items() if type(v) is int} if audit is not None else {}
    assert not preemptions and replays > 0 and len(packets)==len(prompts)
    for key in prompts:
        assert len(outputs[key])==input_meta[key]["max_new_tokens"]
        assert packets[key]["finish_reason"]=="length"
        packets[key].update(output_tokens=len(outputs[key]),
                            output_sha256=sha256(array("I",outputs[key]).tobytes()).hexdigest())
    total=sum(row["output_tokens"] for row in packets.values())
    return dict(label=label, requests=packets, seconds=elapsed, output_tokens=total,
                input_tokens=sum(row["tokens"] for row in input_meta.values()), tok_s=total/elapsed,
                scheduler_steps=steps, active_batch_histogram=dict(active), graph_replays=replays,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                preemptions=preemptions, rank_counts=rank,
                target_before=before_target, target_after=post_target, draft_before=before_draft, draft_after=post_draft,
                median_ttft_seconds=median(row["ttft_seconds"] for row in packets.values()))


def verify_routes(result, args):
    if args.strategy == "A":
        assert result["target_after"] is None and result["draft_after"] is None
        return
    before, after = result["target_before"], result["target_after"]
    if args.model == "gdn":
        assert after["splits"]==16 and len(after["layers"])==8
        assert all(row["full_batch_rounds"] > before["layers"][key]["full_batch_rounds"]
                   for key,row in after["layers"].items()), "No real full-batch grouped verifier in offline timing"
    else:
        assert after["backend"]=="TRITON_MLA" and after["rounds"]>before["rounds"]
    if args.strategy == "F":
        before,after=result["draft_before"],result["draft_after"]
        assert after["budget"]==2048 and after["refreshes"]>before["refreshes"]
        assert all(v>u for u,v in zip(before["draft_graph"]["replays"],after["draft_graph"]["replays"])), (
            "No real draft graph replays in offline timing")
        assert after["last_refresh"]["source"]=="target"
        if args.model=="kda":
            batch_updates=after["refreshes"]-before["refreshes"]-result["rank_counts"]["mixed_serial_calls"]
            assert batch_updates>0, "No GPU-batched refreshes in offline timing"
            result["batched_refreshes"]=batch_updates
        else:
            assert result["rank_counts"]["one_scan"]>0


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--model",choices=("gdn","kda"),required=True)
    p.add_argument("--strategy",choices=("A","B","F"),required=True)
    p.add_argument("--precision",choices=("fp","lq"),required=True)
    p.add_argument("--batch",type=int,default=64)
    p.add_argument("--requests",type=int,default=128)
    p.add_argument("--repeats",type=int,default=3)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    os.environ.update(VLLM_WORKER_MULTIPROC_METHOD="spawn", VLLM_USE_BREAKABLE_CUDAGRAPH="0",
                      PRO6000_GDN_SHARED_VERIFY="1" if args.model=="gdn" and args.strategy!="A"
                      and args.precision=="lq" else "0", PRO6000_GDN_FUSED_VERIFY="0")
    import torch
    import tilelang
    import vllm
    from vllm import EngineArgs
    from vllm.v1.engine.llm_engine import LLMEngine

    card=torch.cuda.get_device_properties(0)
    assert torch.cuda.device_count()==1 and torch.cuda.get_device_capability()==(12,0)
    assert str(card.uuid).lower().removeprefix("gpu-")==capacity.UUID
    assert vllm.__version__=="0.30.0" and tilelang.__version__=="0.1.12"
    cfg=configuration(args)
    prompts, inputs, book=workload(args.base,args.model,args.requests)
    measure.save(args.out/"manifest.json",dict(model=args.model,strategy=args.strategy,precision=args.precision,
        actual_config=cfg,gpu=card.name,uuid=str(card.uuid),vllm=vllm.__version__,tilelang=tilelang.__version__,
        torch=torch.__version__,cuda=torch.version.cuda,author_commit=measure.AUTHOR,
        inputs=inputs,book_sha256=book,length_plan_sha256=sha256((HERE/"offline_lengths.json").read_bytes()).hexdigest(),
        output_protocol="frozen length replay, no EOS stop",
        scheduler_policy="all requests queued at t=0, two length-sorted waves; fan-in first token before speculation",
        engine_model_files=measure.model_files(Path(cfg["model"])),
        drafter_files=measure.model_files(Path(cfg.get("speculative_config",{}).get("model",cfg["model"])))
            if args.strategy!="A" else None))
    with ExitStack() as stack:
        routes=install_paths(args,stack)
        engine=LLMEngine.from_engine_args(EngineArgs(**cfg))
        warm=queue(engine,prompts,inputs,"warm",routes)
        measure.save(args.out/"warm.json",warm)
        state=routes[3]()
        assert len(state["layers"])==(24 if args.model=="gdn" else 18) and state["precision"]==args.precision
        measure.save(args.out/"state_path.json",state)
        rows=[]
        for index in range(1,args.repeats+1):
            r=queue(engine,prompts,inputs,f"r{index}",routes)
            verify_routes(r,args)
            rows.append(r)
            measure.save(args.out/f"r{index}.json",r)
        measure.save(args.out/"summary.json",dict(
            requests=args.requests,max_concurrency=args.batch,repeats=len(rows),
            tok_s=median(r["tok_s"] for r in rows),seconds=median(r["seconds"] for r in rows),
            timed_outputs_per_repeat=[r["output_tokens"] for r in rows],
            graph_replays_per_repeat=[r["graph_replays"] for r in rows],
            peak_reserved_bytes=max(r["peak_reserved_bytes"] for r in rows)))


if __name__=="__main__":
    main()
