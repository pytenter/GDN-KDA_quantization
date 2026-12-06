"""Full-model SGLang pure decode, measured through actual request submission."""
from argparse import ArgumentParser
from array import array
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import time

MODEL = os.environ["PRO_MODEL"]
PRECISION = os.environ["PRO_PRECISION"]
POLICY = os.environ["PRO_POLICY"]
BATCH = int(os.environ["PRO_BATCH"])
STEPS = int(os.environ["PRO_STEPS"])
OUT = Path(os.environ["GDN_EVIDENCE"])
QUAL = os.environ["PRO_PHASE"] == "qual"
NUMERIC_AUDIT = QUAL and os.getenv("PRO_READOUT_LOGITS") == "1"
SPEC = POLICY != "A"
WINDOWED = POLICY in ("C","D","F")
TRACE_VERIFY = os.getenv("PRO_TRACE_VERIFY") == "1" and QUAL and SPEC
KDA_SPLIT_VERIFY = MODEL == "kda" and SPEC and os.getenv("PRO_KDA_VERIFY_FAST") == "1"
WARM = 136 if STEPS == 256 and not QUAL else 8
DEPTH = 4


def write(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def input_data(base, run, label):
    if MODEL == "gdn":
        return json.loads((base / "assets/prompts.json").read_bytes()), base / "assets/tokens"
    return json.loads((run / "inputs/ling_prompts.json").read_bytes()), run / "inputs/ling_tokens"


def install():
    import torch
    from sglang.srt.managers.scheduler import Scheduler
    from state_adapter import bind_fp, bind_lq, PROMPTS

    if PRECISION == "lq":
        bind_lq(BATCH, SPEC)
    else:
        bind_fp()
    if NUMERIC_AUDIT:
        from audit_decode import Audit
        assert MODEL == "kda" and not SPEC
        audit = Audit(OUT, STEPS, BATCH)
        audit.install(Scheduler)
    if SPEC:
        from sglang.srt.speculative.eagle_worker_v2 import EagleDraftWorker as Worker
        if KDA_SPLIT_VERIFY:
            from kda_target_split import install as install_split
            install_split()
        draft_counts = Counter()
        if MODEL == "gdn":
            init = Worker.__init__
            def share(worker, *args, **kwargs):
                init(worker, *args, **kwargs)
                mtp = worker.draft_runner.model
                assert type(mtp).__name__ == "Qwen3_5ForCausalLMMTP"
                target = worker.target_worker.model_runner.model
                embed, head = target.get_embed_and_head()
                mtp.set_embed_and_head(embed, head)
                draft_embed, draft_head = mtp.get_embed_and_head()
                assert draft_embed.data_ptr() == embed.data_ptr() and draft_head.data_ptr() == head.data_ptr()
            Worker.__init__ = share
        else:
            init = Worker.__init__
            def verify_ling(worker, *args, **kwargs):
                init(worker, *args, **kwargs)
                draft = worker.draft_runner.model
                actual = type(draft).__name__
                assert "Bailing" in actual and "NextN" in actual, actual
                write(OUT / "draft.json", dict(architecture=actual, single_mla_layer=True))
            Worker.__init__ = verify_ling
        if WINDOWED:
            from draft_batch import install as install_draft
            install_draft()

        def instrument(execute_method, runner_name, key):
            original = getattr(Worker, execute_method)
            def counted(worker, *args, **kwargs):
                graph = getattr(worker, runner_name, None)
                if graph is not None and not getattr(graph, "_decode_clock_wrapped", False):
                    execute = graph.execute
                    def replay(*a, **kw):
                        draft_counts[key] += 1
                        return execute(*a, **kw)
                    graph.execute = replay
                    graph._decode_clock_wrapped = True
                return original(worker, *args, **kwargs)
            setattr(Worker, execute_method, counted)
        instrument("draft", "cuda_graph_runner", "draft")
        instrument("_draft_extend_for_decode", "cuda_graph_runner_for_draft_extend", "extend")

    launch = Scheduler.run_batch
    deliver = Scheduler.process_batch_result
    states = {}
    if TRACE_VERIFY:
        import trace_verify
        trace_verify.install()
    if BATCH > 2:
        # Reconsider prefill admission when a chunk already occupied the last
        # slot on a prior scheduler pass. No decode has entered the clock yet.
        schedule_prefill = Scheduler._get_new_batch_prefill_raw
        def admit_remaining(scheduler, *args, **kwargs):
            running = kwargs.get("running_batch")
            if running is not None and len(running.reqs)<BATCH and scheduler.waiting_queue:
                running.batch_is_full=False
            return schedule_prefill(scheduler,*args,**kwargs)
        Scheduler._get_new_batch_prefill_raw = admit_remaining
    def physical_clock(scheduler, reqs):
        if PRECISION != "lq":
            return None
        import state_adapter
        runner = scheduler.tp_worker.model_runner
        manager = state_adapter.MANAGER
        assert manager is not None and runner.req_to_token_pool is manager.pool
        req_slots = torch.tensor([req.kv.req_pool_idx for req in reqs], device="cuda", dtype=torch.int64)
        slots = manager.pool.get_mamba_indices(req_slots).long()
        first, last = next(iter(manager.layers.values())), list(manager.layers.values())[-1]
        assert first.live.codes.dtype == last.live.codes.dtype == torch.int8
        first_count = first.live.clock[slots].tolist()
        assert last.live.clock[slots].tolist() == first_count
        return dict(zip((req.rid for req in reqs),first_count))
    if os.getenv("PRO_ADMISSION_DEBUG") == "1":
        from sglang.srt.managers.schedule_policy import PrefillAdder
        native_admit = PrefillAdder.add_one_req_ignore_eos
        def observe_admission(adder, req):
            result = native_admit(adder, req)
            if result.name == "NO_TOKEN":
                print("ADMISSION", result.name, req.rid, adder.cur_rem_tokens,
                      adder.rem_total_tokens, len(req.full_untruncated_fill_ids),
                      req.sampling_params.max_new_tokens, adder._mamba_gap_budget_for_req(req),
                      adder.req_states, flush=True)
            return result
        PrefillAdder.add_one_req_ignore_eos = observe_admission

    def timed(scheduler, batch, *args, **kwargs):
        if batch.forward_mode.is_extend():
            for req in batch.reqs:
                slot = req.kv.req_pool_idx
                assert slot is not None
                PROMPTS[slot] = len(req.origin_input_ids)
        if not batch.forward_mode.is_decode() or len(batch.reqs) != BATCH:
            return launch(scheduler, batch, *args, **kwargs)
        reqs = batch.reqs
        group = reqs[0].rid.split("_", 1)[0]
        if not group.startswith("m"):
            return launch(scheduler, batch, *args, **kwargs)
        assert all(req.rid.startswith(group + "_") for req in reqs)
        rids = tuple(req.rid for req in reqs)
        if group not in states:
            states[group] = dict(seen=0, launched=0, finished=0, committed=Counter(), accepted=Counter(),
                                 graph=0, batch_hist=Counter(), group=group, row_order=rids,
                                 committed_per_round=[] if SPEC else None)
        state = states[group]
        state["seen"] += 1
        if not WARM < state["seen"] <= WARM + STEPS:
            return launch(scheduler, batch, *args, **kwargs)
        if state["launched"] == 0:
            slots = {req.rid: req.kv.req_pool_idx for req in reqs}
            assert None not in slots.values() and len(set(slots.values())) == BATCH
            state["slots"] = slots
            state["prefix_input_tokens"] = {req.rid: len(req.origin_input_ids) for req in reqs}
            state["positions_at_start"] = {req.rid: req.seqlen for req in reqs}
            state["output_at_start"] = {req.rid: len(req.output_ids) for req in reqs}
            state["w16_clock_start"] = physical_clock(scheduler,reqs)
            if WINDOWED:
                import draft_batch as module
                state["refresh_start"] = {rid: len(module.EVENTS[slot]) for rid, slot in slots.items()}
                state["events_module"] = module
                if QUAL:
                    state["init_selected_sha256"] = {}
                    for rid,slot in slots.items():
                        initial=[entry for entry in module.EVENTS[slot] if entry["prefill"]]
                        if initial:
                            assert len(initial)==1
                            state["init_selected_sha256"][rid]=sha256(json.dumps(initial[0]["selected"]).encode()).hexdigest()
            if SPEC:
                state["graph_start"] = dict(draft_counts)
            print(f"CLOCK_START group={group} actual_batch={len(rids)} steps={STEPS}",flush=True)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            state["elapsed"] = None
            state["started"] = time.perf_counter()
        assert not scheduler.enable_overlap
        assert state["slots"] == {req.rid: req.kv.req_pool_idx for req in reqs}
        result = launch(scheduler, batch, *args, **kwargs)
        state["launched"] += 1
        state["graph"] += int(result.can_run_cuda_graph)
        state["batch_hist"][len(reqs)] += 1
        result._pro_timing = (state, rids)
        return result

    def committed(scheduler, batch, result):
        measuring = getattr(result, "_pro_timing", None)
        answer = deliver(scheduler, batch, result)
        if TRACE_VERIFY and batch.forward_mode.is_decode():
            trace_verify.consume(batch,result)
        if measuring is None:
            return answer
        state, rids = measuring
        if state["finished"] + 1 == STEPS:
            torch.cuda.synchronize()
            state["elapsed"] = time.perf_counter() - state["started"]
            state["peak_allocated"] = torch.cuda.max_memory_allocated()
            state["peak_reserved"] = torch.cuda.max_memory_reserved()
        if SPEC:
            assert result.accept_lens is not None and result.accept_lens.is_cpu
            lengths = result.accept_lens.tolist()
            assert len(lengths) == BATCH and all(1 <= n <= DEPTH for n in lengths)
            if rids!=state["row_order"]:
                by_request=dict(zip(rids,lengths))
                state["committed_per_round"].append([by_request[rid] for rid in state["row_order"]])
            else:
                state["committed_per_round"].append(lengths)
        else:
            lengths = [1] * BATCH
        for rid, n in zip(rids, lengths):
            state["committed"][rid] += n
            if SPEC:
                state["accepted"][rid] += n - 1
        state["finished"] += 1
        if state["finished"] != STEPS:
            return answer
        assert state["launched"] == state["graph"] == STEPS
        assert state["batch_hist"] == {BATCH: STEPS}
        state["positions_at_end"] = {req.rid: req.seqlen for req in batch.reqs}
        for req in batch.reqs:
            assert len(req.output_ids) - state["output_at_start"][req.rid] == state["committed"][req.rid]
        if PRECISION == "lq":
            state["w16_clock_end"] = physical_clock(scheduler,batch.reqs)
            first,last = state["w16_clock_start"],state["w16_clock_end"]
            assert all(last[rid]-first[rid]==state["committed"][rid] for rid in rids)
            state["w16_writes"] = {rid:last[rid]//16-first[rid]//16 for rid in rids}
            if STEPS==64 and not SPEC:
                assert all(writes==4 for writes in state["w16_writes"].values())
        if SPEC:
            graph_start = state.pop("graph_start")
            state["draft_graph"] = {name: draft_counts[name] - graph_start.get(name, 0)
                                    for name in ("draft","extend")}
            assert state["draft_graph"] == {"draft": STEPS, "extend": STEPS}, state["draft_graph"]
        if WINDOWED:
            module = state.pop("events_module")
            state["refreshes"] = {}
            for rid,slot in state["slots"].items():
                offset=state["refresh_start"][rid]
                selected=module.EVENTS[slot][offset:]
                clocks=module.REFRESH_TIMERS[slot][offset:]
                assert len(selected)==len(clocks)
                state["refreshes"][rid]=[dict(event,gpu_ms=begin.elapsed_time(end))
                                        for event,(begin,end) in zip(selected,clocks)]
            if POLICY == "C":
                assert not any(state["refreshes"].values())
        state["output_hash"] = {req.rid: sha256(array("I",req.output_ids).tobytes()).hexdigest()
                                for req in batch.reqs}
        if QUAL:
            state["greedy_ids"] = {req.rid: list(req.output_ids) for req in batch.reqs}
            state["accept_lengths_last"] = dict(zip(rids, lengths)) if SPEC else None
        if NUMERIC_AUDIT:
            audit.finalize(batch.reqs, state["output_at_start"])
        if TRACE_VERIFY:
            state["verify_trace"] = {rid: trace_verify.SUBMISSIONS[rid] for rid in rids}
            state["verify_state_commits"] = trace_verify.COMMITS[:]
        total = sum(state["committed"].values())
        state.update(model=MODEL, precision=PRECISION, policy=POLICY, batch=BATCH, steps=STEPS,
                     warm_full_batch_steps=WARM, total=total, tokens_per_second=total/state["elapsed"],
                     proposed=STEPS*BATCH*3 if SPEC else None,
                     per_round_per_request=total/(STEPS*BATCH) if SPEC else None,
                     seconds_per_round=state["elapsed"]/STEPS)
        write(OUT/f'{state["group"]}.json', state)
        return answer
    Scheduler.run_batch = timed
    Scheduler.process_batch_result = committed


def main():
    import torch
    import triton
    import sglang
    import flashinfer
    from sglang.srt.server_args import ServerArgs

    parser = ArgumentParser()
    parser.add_argument("base", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--context", choices=("4096","32K"), required=True)
    parser.add_argument("--repeat", type=int, required=True)
    args = parser.parse_args()
    book, input_files = input_data(args.base, args.run, args.context)
    groups = json.loads(args.plan.read_text())
    assert groups and all(len(group) == BATCH for group in groups)
    limit = max(book["inputs"][case]["inputs"][args.context]["n"] for group in groups for case in group)
    for group in groups:
        assert all(case in book["ordered"] for case in group)
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (12,0)
    gpu = torch.cuda.get_device_properties(0)
    assert gpu.name == "NVIDIA RTX PRO 6000 Blackwell Server Edition"
    count = (4 if SPEC else 1) * (STEPS + WARM) + 128
    context = 4352 if args.context == "4096" else (limit + count + 1023) // 1024 * 1024
    chunk = 8192
    # Prefill admission reserves an additional chunk, including partially admitted requests.
    # Leave this capacity outside the fixed output and context limits.
    token_pool = BATCH * (limit + count + 2048) + chunk
    if MODEL == "gdn":
        model, draft = [args.base / "assets/Qwen3.5-9B"] * 2
        extra = ["--language-only"]
        model_pin = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
        mtp_pin = model_pin
    else:
        model = args.run / "assets/Ling-3.0-tiny"
        draft = args.run / "assets/Ling-MTP-verified"
        model_pin = "e3a47d5b986e7141b6efd62597d598ebb392060d"
        mtp_pin = "43bda2b471817329b0d701e5e0c67996779b04cee377ac55205922b0cf960de6"
        extra = ["--trust-remote-code","--moe-runner-backend","triton","--enable-deterministic-inference","--json-model-override-args",
                 json.dumps(dict(max_position_embeddings=262144,
                 rope_scaling=dict(rope_type="yarn",factor=2.0,original_max_position_embeddings=131072)))]
    graph = dict(decode=dict(backend="full", bs=[BATCH], max_bs=BATCH), prefill=dict(backend="disabled"))
    flags = ["--model-path", str(model), "--dtype","bfloat16","--tp-size","1","--context-length",str(context),
             "--max-total-tokens",str(token_pool),"--mem-fraction-static","0.90","--sampling-backend","pytorch",
             "--attention-backend","triton","--linear-attn-backend","triton","--cuda-graph-config",json.dumps(graph),
             "--disable-overlap-schedule","--disable-radix-cache","--mamba-radix-cache-strategy","no_buffer",
             "--mamba-ssm-dtype","float32","--max-running-requests",str(BATCH+int(BATCH>2)),
             "--chunked-prefill-size",str(chunk),"--max-prefill-tokens",str(chunk),
             "--stream-interval","1","--host","127.0.0.1","--port","32961","--random-seed","1",
             "--decode-log-interval","10000000"] + extra
    if SPEC:
        flags += ["--speculative-algorithm","NEXTN","--speculative-draft-model-path",str(draft),
                  "--speculative-eagle-topk","1","--speculative-num-steps","3","--speculative-num-draft-tokens","4",
                  "--speculative-accept-threshold-single","1.0","--speculative-accept-threshold-acc","1.0"]
    cli = ArgumentParser()
    ServerArgs.add_cli_args(cli)
    server = ServerArgs.from_cli_args(cli.parse_args(flags))
    cases = {case:book["inputs"][case]["inputs"][args.context] for group in groups for case in group}
    write(OUT/"manifest.json", dict(model=MODEL, precision=PRECISION, policy=POLICY, batch=BATCH, steps=STEPS,
          warm=WARM, repeat=args.repeat, phase=os.environ["PRO_PHASE"], context_label=args.context,
          actual_input_tokens=[min(r["n"] for r in cases.values()),limit], sources=cases, cfg=flags,
          token_budget=token_pool, fixed_rounds=True, ignore_eos=True, scheduler="synchronous",
          groups=groups, python=platform.python_version(), torch=torch.__version__, cuda=torch.version.cuda,
          triton=triton.__version__, sglang=sglang.__version__, flashinfer=flashinfer.__version__,
          engine_source_commit="0bcd822377da7b5718e674eaf9c870d349424dd1", gpu=gpu.name,
          use_graph=True, power_limit_w=600, uuid=os.environ["CUDA_VISIBLE_DEVICES"],
          kda_ordinary_step=(os.environ.get("PRO_KDA_ORDINARY_STEP", "dense") if PRECISION=="lq" else "native_fp32"),
          model_revision=model_pin, mtp_revision_or_sha256=mtp_pin if SPEC else None,
          target_attention_verify="batched split-KV full-history MLA" if KDA_SPLIT_VERIFY else ("native Triton full-history" if SPEC else None),
          draft_history_budget=int(os.environ["DRAFT_KV_BUDGET"]) if WINDOWED else None,
          W16=PRECISION=="lq", proposal_depth=3 if SPEC else None,
          verification_positions=DEPTH if SPEC else None, dataset_revision=book["revision"],
          source_sha256={src.name:sha256(src.read_bytes()).hexdigest()
                         for src in sorted(Path(__file__).parent.glob("*.py"))}))
    install()
    engine = sglang.Engine(server_args=server)
    try:
        actual = engine.get_server_info()
        write(OUT/"engine.json", actual)
        required = max(sum(cases[case]["n"] for case in group) for group in groups) + BATCH*count
        actual_tokens = actual.get("max_total_num_tokens")
        if actual_tokens is not None and actual_tokens < required:
            raise RuntimeError(f"Full-batch KV capacity rejected: pool={actual_tokens}, required={required}")
        for i, group in enumerate(groups):
            ids = []
            for case in group:
                raw = (input_files / f"{case}.{args.context}.u32").read_bytes()
                item = cases[case]
                assert sha256(raw).hexdigest() == item["sha256"] and len(raw) == item["n"]*4
                ids.append(list(array("I", raw)))
            rids = [f"m{i}_{j}_{case}" for j,case in enumerate(group)]
            receipt = OUT/f"m{i}.json"
            print(f"BEGIN {i} requests={len(rids)} prompt_tokens={min(map(len,ids))}..{max(map(len,ids))}",flush=True)
            max_output = (4 if SPEC else 1) * (STEPS + WARM) + 8
            stream = engine.generate(input_ids=ids, rid=rids, stream=True, sampling_params=dict(
                temperature=0,top_k=1,top_p=1,sampling_seed=1,ignore_eos=True,max_new_tokens=max_output))
            try:
                for _ in stream:
                    if receipt.is_file():
                        break
            finally:
                stream.close()
                for rid in rids:
                    engine.tokenizer_manager.abort_request(rid)
            assert receipt.is_file(), "No completed full-batch decode receipt"
            drained = engine.loop.run_until_complete(engine.tokenizer_manager.flush_cache(timeout_s=30))
            assert drained.success, drained.message
            print(f"END {i} {json.loads(receipt.read_bytes())['tokens_per_second']:.3f} tok/s",flush=True)
    finally:
        engine.shutdown()


if __name__ == "__mp_main__":
    install()
elif __name__ == "__main__":
    main()
