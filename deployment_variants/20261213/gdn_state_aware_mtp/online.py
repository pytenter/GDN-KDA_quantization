"""Run untrained depth policies on continuous native Qwen NEXTN execution."""

from argparse import ArgumentParser
from collections import defaultdict
from functools import wraps
from pathlib import Path
from time import perf_counter, perf_counter_ns
from types import SimpleNamespace
import os

from policies import DEPTHS, History, best_rate, h_targets, hibana
from prepare import CAP, DATASETS, file_hash, ids_hash, read
import runner


def install():
    import torch
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
    from sglang.srt.model_executor.runner.decode_cuda_graph_runner import DecodeCudaGraphRunner
    from sglang.srt.speculative import eagle_worker_v2 as eagle
    from sglang.srt.speculative.eagle_draft_cuda_graph_runner import EAGLEDraftCudaGraphRunner
    from sglang.srt.speculative.eagle_draft_extend_cuda_graph_runner import EAGLEDraftExtendCudaGraphRunner
    from sglang.srt.runtime_context import get_spec

    import paired
    from features import vocab_entropy

    path = Path(os.environ["ONLINE_OUTPUT"])
    config = read(Path(os.environ["ONLINE_CONFIG"]))
    mode = config["method"]
    diagnostic = config["diagnostic"]
    qualification = mode=="switch-check"
    check_commits = diagnostic
    applier = {}
    runner.install()
    paired.install({"prompts":[]},path,False,runtime_factory=lambda apply:applier.update(apply=apply))
    native_fw = eagle.EAGLEWorkerV2.forward_batch_generation
    native_verify = eagle.EAGLEWorkerV2.verify
    native_mtp = eagle.EagleDraftWorker.draft
    native_tail = eagle.EagleDraftWorker._draft_extend_for_decode
    save = Scheduler.get_internal_state
    processed = Scheduler.process_batch_result
    records = defaultdict(list)
    previous = {}
    last_depth = {}
    histories = defaultdict(History)
    last_done = {}
    active = None

    def select(worker,k):
        applier["apply"](worker,k)

    def inspect_graph(owner,tag):
        real = owner.execute
        @wraps(real)
        def execute(self,*args,**kwargs):
            result = real(self,*args,**kwargs)
            if active is not None:
                active["graphs"][tag] = (self.raw_bs,self.bs)
            return result
        owner.execute = execute

    def event_stage(label,call):
        if active is None or not diagnostic:
            return call()
        begin,end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        begin.record()
        value = call()
        end.record()
        active["events"][label] = (begin,end)
        return value

    def svip_draft(worker, batch, threshold):
        # Compute actual added proposals one at a time. Fixed-depth proposal
        # graphs are monolithic, so this baseline uses eager MTP steps.
        # Target verification and draft extension retain native shape graphs.
        draft = worker.draft_worker
        assert worker.topk == 1 and draft.hot_token_id is None and not get_spec().speculative_use_rejection_sampling
        inp = batch.spec_info
        fb,_ = eagle.prepare_for_draft(inp,worker.req_to_token_pool,batch,draft.cuda_graph_runner,
                                      draft.draft_runner,1,7)
        draft.draft_attn_backend.init_forward_metadata(fb)
        fb.mark_forward_metadata_ready()
        loc = eagle.per_step_draft_out_cache_loc(fb.out_cache_loc,1,1,7)
        token = inp.topk_index
        hidden = inp.hidden_states
        emitted = [token]
        additional = 0
        for i in range(6):
            fb.input_ids = token.flatten()
            fb.out_cache_loc = loc[i]
            fb.spec_info.hidden_states = hidden
            with forward_context(ForwardContext(attn_backend=draft.draft_attn_backend.attn_backends[i])):
                output = draft.draft_runner.forward(fb).logits_output
            logits = output.next_token_logits
            token = torch.argmax(logits,dim=-1,keepdim=True)
            emitted.append(token)
            hidden = output.hidden_states
            fb.positions.add_(1)
            additional += 1
            if 3<=len(emitted)<7:
                started = perf_counter_ns()
                entropy = float(vocab_entropy(logits)[0])
                active["decision_ns"] += perf_counter_ns()-started
                if entropy>threshold*threshold:
                    break
        k = len(emitted)
        assert additional == k-1 and k in DEPTHS
        began = perf_counter_ns()
        select(worker,k)
        active["decision_ns"] += perf_counter_ns()-began
        active["proposal_model_calls"] = additional
        chain = torch.cat(emitted,dim=1)
        return eagle.build_eagle_verify_input(
            batch,inp,draft._topk1_parents_prealloc[:1],draft._topk1_score_indices_prealloc[:1],chain,None,
            target_worker=worker.target_worker,topk=1,num_steps=k,num_draft_tokens=k+1,
            tree_mask_mode=draft.tree_mask_mode,device=draft.device,
        )

    @wraps(native_mtp)
    def proposal(self,batch):
        if active is None:
            return native_mtp(self,batch)
        if mode=="svip":
            return event_stage("proposal",lambda:svip_draft(active["worker"],batch,active["threshold"]))
        active["proposal_model_calls"] = active["k"]-1
        return event_stage("proposal",lambda:native_mtp(self,batch))

    @wraps(native_tail)
    def tail(self,*args,**kwargs):
        return event_stage("draft_extend",lambda:native_tail(self,*args,**kwargs))

    @wraps(native_verify)
    def verify(self,batch,*args,**kwargs):
        if active is None:
            return native_verify(self,batch,*args,**kwargs)
        active["width"] = batch.spec_info.draft_token_num
        active["k"] = self.speculative_num_steps
        assert batch.spec_info.draft_token.numel()==active["width"]==active["k"]+1
        if check_commits:
            active["positions"] = batch.spec_info.positions.tolist()
            active["candidates"] = batch.spec_info.draft_token.tolist()
        return event_stage("target_verify",lambda:native_verify(self,batch,*args,**kwargs))

    def ring(worker,batch):
        rp = worker.req_to_token_pool
        slot = int(rp.translate_mamba_indices(rp.get_mamba_indices(batch.req_pool_indices))[0])
        return [int(getattr(rp.mamba_pool,f"replayssm_{f}")[slot]) for f in ("write_pos","cache_base","is_flush")]

    @wraps(native_fw)
    def forward(self,batch,*args,**kwargs):
        nonlocal active
        if not batch.forward_mode.is_decode() or len(batch.reqs)!=1:
            return native_fw(self,batch,*args,**kwargs)
        req,=batch.reqs
        parts = req.rid.split(":")
        if len(parts)!=4 or parts[0]!="state-online":
            return native_fw(self,batch,*args,**kwargs)
        _,group,key,_ = parts
        record = active = dict(rid=req.rid,key=key,group=group,graphs={},events={},decision_ns=0,worker=self)
        start = perf_counter_ns()
        if mode=="fixed5":
            k = 5
        elif qualification:
            k = (3,7,4,6,5)[histories[req.rid].total%5]
        elif mode in ("hibana","ema-cost"):
            hist = histories[req.rid]
            if req.rid in previous:
                old_k,lens = previous.pop(req.rid)
                n = int(lens[0])
                hist.observe(old_k,n-1,n)
            params = config["tuning"][key]
            k = hibana(hist.q,params["c"]) if mode=="hibana" else best_rate(h_targets(hist.q),params["cost"])
        elif mode=="svip":
            k = 7
            active["threshold"] = config["tuning"][key]["svip_h"]
        else:
            raise ValueError(mode)
        select(self,k)
        active["k"] = k
        record["decision_ns"] = perf_counter_ns()-start if mode!="fixed5" else 0
        if check_commits:
            before = ring(self,batch)
            prefix = int(batch.seq_lens[0])
        try:
            result = native_fw(self,batch,*args,**kwargs)
            assert result.speculative_num_draft_tokens==record["width"]
            expect = {"target":(1,1),"extend":(1,1)}
            if mode!="svip":
                expect["draft"] = (1,1)
            assert record["graphs"]==expect and result.can_run_cuda_graph
            graph = self.target_worker.model_runner.decode_cuda_graph_runner
            assert graph.raw_num_token == record["width"]
            actual_k = record["k"]
            assert record["proposal_model_calls"]==actual_k-1
            if mode in ("hibana","ema-cost"):
                previous[req.rid] = (actual_k,result.accept_lens)
            if check_commits:
                moved = int(result.accept_lens[0])
                if qualification:
                    histories[req.rid].observe(actual_k,moved-1,moved)
                assert record["positions"] == list(range(prefix,prefix+actual_k+1))
                assert result.new_seq_lens.tolist()==[prefix+moved]
                seq = result.next_token_ids.reshape(-1)[:moved].tolist()
                assert seq[:-1] == record["candidates"][1:moved]
                assert moved==actual_k+1 or seq[-1]!=record["candidates"][moved]
                old,base,flush = before
                advance = moved if flush else old+moved
                assert flush or old+actual_k+1<=16
                after = [advance,(base+old)%16 if flush else base,int(advance+2*(actual_k+1)>16)]
                assert ring(self,batch)==after
                record.update(ring_before=before,ring_after=after)
            record["switched"] = last_depth.get(req.rid,actual_k)!=actual_k
            last_depth[req.rid] = actual_k
            record.pop("worker")
            result.online_depth_record = record
            return result
        finally:
            active = None

    @wraps(processed)
    def process(self,batch,result):
        record = getattr(result,"online_depth_record",None)
        if len(batch.reqs)==1:
            req,=batch.reqs
            rid=req.rid
            before=len(req.output_ids_through_stop)
            processed(self,batch,result)
            now=perf_counter_ns()
            if record is not None:
                prev=last_done[rid]
                recorded,=result.num_correct_drafts_per_req_cpu
                count=len(req.output_ids_through_stop)
                record.update(accepted=recorded,before=before,after=count,wall_ns=now-prev)
                if count>before:
                    records[rid].append(record)
            last_done[rid]=now
            return
        return processed(self,batch,result)

    @wraps(save)
    def export(self,*args,**kwargs):
        info = save(self,*args,**kwargs)
        if diagnostic and records:
            torch.cuda.synchronize()
        for rid, rows in records.items():
            for record in rows:
                record["gpu_ms"] = {name:a.elapsed_time(b) for name,(a,b) in record.pop("events").items()}
            runner.write(path/"rounds"/f"{rid}.json",rows)
            previous.pop(rid,None)
            last_depth.pop(rid,None)
            histories.pop(rid,None)
            last_done.pop(rid,None)
        records.clear()
        return info

    eagle.EAGLEWorkerV2.forward_batch_generation = forward
    eagle.EAGLEWorkerV2.verify = verify
    eagle.EagleDraftWorker.draft = proposal
    eagle.EagleDraftWorker._draft_extend_for_decode = tail
    Scheduler.process_batch_result = process
    Scheduler.get_internal_state = export
    inspect_graph(DecodeCudaGraphRunner,"target")
    inspect_graph(EAGLEDraftCudaGraphRunner,"draft")
    inspect_graph(EAGLEDraftExtendCudaGraphRunner,"extend")


def run_request(engine,key,ids,cap):
    options = dict(temperature=0,top_k=1,top_p=1.0,sampling_seed=1,max_new_tokens=cap,
                   ignore_eos=False,no_stop_trim=True)
    start=perf_counter()
    first=None
    for packet in engine.generate(input_ids=ids,sampling_params=options,rid=key,stream=True):
        meta=packet["meta_info"]
        if first is None and meta["completion_tokens"]:
            first=(perf_counter(),meta["completion_tokens"])
    end=perf_counter()
    output=packet["output_ids"]
    assert first is not None and len(output)==meta["completion_tokens"]
    assert meta["prompt_tokens"]==len(ids) and meta["id"]==key
    assert not meta.get("cached_tokens",0) and not meta.get("num_retractions",0)
    return dict(ids=output,output_sha256=ids_hash(output),output_tokens=len(output),
                first_tokens=first[1],decode_tokens=len(output)-first[1],ttft=first[0]-start,
                seconds=end-start,decode_seconds=end-first[0],stop=meta["finish_reason"],
                verify_count=meta.get("spec_verify_ct"),accepted=meta.get("spec_accepted_drafts"),
                proposed=meta.get("spec_proposed_drafts"))


def cli():
    import sglang
    import torch
    import triton
    from sglang.srt.server_args import ServerArgs

    p=ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--method",choices=("fixed5","hibana","ema-cost","svip","switch-check"),required=True)
    p.add_argument("--tuning",type=Path,required=True)
    p.add_argument("--repeat",type=int,default=0)
    p.add_argument("--diagnostic",action="store_true")
    a=p.parse_args()
    root=Path(os.environ["MOTIVATION_ROOT"])
    out=a.output.resolve()
    for d in ("requests","rounds"):
        (out/d).mkdir(parents=True,exist_ok=True)
    plan=read(root/"plan-original.json")
    config=dict(method=a.method,diagnostic=a.diagnostic,tuning=read(a.tuning),
                repeat=a.repeat,calibration_sha256=file_hash(a.tuning))
    runner.write(out/"config.json",config)
    archive=plan["archived_manifest"]
    flags=SimpleNamespace(config="B-Replay",eager=False,batch=1,mem_fraction=.94,port=33792,phase="speed")
    capacity=int(archive["argv"][archive["argv"].index("--context-length")+1])
    argv=runner.flags(flags,root/"models/Qwen3.5-9B",capacity,capacity+32,4096)
    argv[argv.index("--speculative-num-steps")+1]="7"
    argv[argv.index("--speculative-num-draft-tokens")+1]="8"
    parser=ArgumentParser()
    ServerArgs.add_cli_args(parser)
    parsed=ServerArgs.from_cli_args(parser.parse_args(argv))
    props=torch.cuda.get_device_properties(0)
    assert props.name==archive["gpu"] and "GPU-"+str(props.uuid).removeprefix("GPU-")==archive["gpu_uuid"]
    runner.write(out/"manifest.json",dict(argv=argv,gpu=props.name,gpu_uuid=archive["gpu_uuid"],
                 model=archive["model"],method=a.method,repeat=a.repeat,diagnostic=a.diagnostic,
                 tuning_sha256=file_hash(a.tuning),ring=16,sglang=sglang.__version__,
                 torch=torch.__version__,triton=triton.__version__,cuda=torch.version.cuda,
                 engine_plan_sha256=file_hash(root/"plan-original.json"),depths=list(DEPTHS),
                 sampling=dict(seed=1,temperature=0,top_k=1,top_p=1,cap=CAP,ignore_eos=False)))
    os.environ.update(ONLINE_OUTPUT=str(out),ONLINE_CONFIG=str(out/"config.json"),MOTIVATION_CONFIG="B-Replay")
    inputs={g:read(root/"inputs"/f"{g}.json") for g in DATASETS}
    todo=plan["prompts"]
    if a.diagnostic:
        todo=[sorted((x for x in todo if x["group"]==g),
                     key=lambda x:(x["archived_output_tokens"],x["key"]))[7] for g in DATASETS]
    if a.repeat%2:
        todo=todo[::-1]
    install()
    done,thread,device_memory = runner.peak_monitor()
    engine=None
    try:
        engine=sglang.Engine(server_args=parsed)
        physical=engine.get_server_info()["internal_states"][0]["motivation"]
        assert physical["periodic_replay"] and physical["ring_length"]==16 and not physical["snapshot"]
        assert physical["buffers"]["temporal"]["dtype"]=="torch.float32"
        assert physical["state_kv_dtype"]=="torch.bfloat16"
        runner.write(out/"physical.json",physical)
        for g in DATASETS:
            p0=inputs[g]["warm"][0]
            run_request(engine,f"warming-{g}",p0["input_ids"],32)
        for prompt in todo:
            group,key=prompt["group"],prompt["key"]
            output=out/"requests"/f"{key}.json"
            rid=f"state-online:{group}:{key}:{a.repeat}"
            raw=out/"rounds"/f"{rid}.json"
            if output.exists():
                receipt=read(output)
                assert receipt["raw_rounds"]==file_hash(raw)
                assert receipt["input_sha256"]==prompt["input_sha256"]
                assert receipt["method"]==a.method and receipt["repeat"]==a.repeat
                continue
            case=inputs[group]["cases"][prompt["index"]]
            assert case["id"]==prompt["prompt_id"] and prompt["input_sha256"]==ids_hash(case["input_ids"])
            result=run_request(engine,rid,case["input_ids"],CAP)
            summary=engine.get_server_info()["internal_states"][0]["motivation"]
            rows=read(raw)
            assert rows[0]["before"]==1
            assert rows[-1]["after"]==result["output_tokens"]
            assert sum(x["after"]-x["before"] for x in rows)==result["output_tokens"]-1
            assert result["stop"]["type"] in ("stop","length")
            assert len(rows)==result["verify_count"]
            if a.method=="switch-check":
                assert len({x["width"] for x in rows})==5 and any(x["ring_before"][2] for x in rows)
                assert any(x["accepted"]==0 for x in rows) and any(x["accepted"]==x["k"] for x in rows)
            result.update(group=group,key=key,input_sha256=prompt["input_sha256"],method=a.method,
                          repeat=a.repeat,raw_rounds=file_hash(raw),rounds=len(rows),
                          torch_allocator=summary["allocator"])
            runner.write(output,result)
            print("ONLINE_PROMPT",a.method,a.repeat,key,result["output_tokens"],len(rows),
                  round(result["seconds"],2),sorted(set(x["k"] for x in rows)),flush=True)
    finally:
        if engine is not None:
            engine.shutdown()
        done.set()
        thread.join(timeout=4)
        runner.write(out/"memory.json",dict(samples=device_memory,
                     peak_mib=max((x[1] for x in device_memory),default=None)))
    runner.write(out/"complete.json",dict(passed=True,prompts=len(todo),method=a.method,repeat=a.repeat))
