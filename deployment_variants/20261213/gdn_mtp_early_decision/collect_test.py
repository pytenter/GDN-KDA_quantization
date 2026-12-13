"""Capture the actual first seven native MTP proposals on frozen or new prefixes."""

from argparse import ArgumentParser
from collections import defaultdict
from copy import copy
from functools import wraps
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
import os

from plan import write
from prepare import CAP, DATASETS, DEPTHS, file_hash, ids_hash, read
import runner


CUTS=(4,12,24,44,72,112,172,264,404,620,950,1450,2220,3400)
STATS=("p1","p2","probability_margin","logit_margin","entropy","entropy_top8","logp","p1_top8")


def install():
    import numpy as np
    import torch
    from sglang.srt.layers.logits_processor import LogitsProcessor
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.models.qwen3_5_mtp import Qwen3_5ForCausalLMMTP
    from sglang.srt.speculative import eagle_worker_common
    from sglang.srt.speculative.eagle_draft_cuda_graph_runner import EAGLEDraftCudaGraphRunner
    from sglang.srt.speculative.eagle_worker_v2 import EAGLEWorkerV2

    from features import logits_metrics
    import attention
    import paired_test as paired

    torch.set_float32_matmul_precision("highest")
    root=Path(os.environ["MOTIVATION_ROOT"])
    phase=os.environ["EARLY_PHASE"]
    output=Path(os.environ["EARLY_OUTPUT"])
    plan=read(output/"plan.json")
    cases={p["key"]:p for p in plan["prompts"]}
    points={p["key"]:{s["position"]:s for s in p["samples"]} for p in plan["prompts"]}
    control={}
    runner.install()
    paired.install({"prompts":[]},output,phase=="qual",
                   runtime_factory=lambda apply,run_round,extend:control.update(
                       apply=apply,branch=run_round,extend=extend))
    native=EAGLEWorkerV2.forward_batch_generation
    sample_native=eagle_worker_common.eagle_sample
    status_native=Scheduler.get_internal_state
    mtp_native=Qwen3_5ForCausalLMMTP.forward
    head_native=LogitsProcessor.forward
    capture_native=EAGLEDraftCudaGraphRunner.capture_one_shape

    old={}
    history=defaultdict(list)
    features=defaultdict(list)
    branches=defaultdict(list)
    cursor=defaultdict(int)
    ready={}
    warmed=set()
    qualify=[]
    refs={4:[],8:[]}
    extend_ref=None
    active_teacher=None
    take_head=False
    head_ref=None

    def old_rows(case):
        key=case["key"]
        if key in old:
            return old[key]
        stage=root/"previous/results"/case["source_split"]
        hist=stage/"history"/f"{key}.json"
        former=root/"previous"/case["old_branch"]
        assert file_hash(hist)==case["old_history_sha256"]
        assert file_hash(former)==case["old_branch_sha256"]
        old[key]=({r["position"]:r for r in read(hist)},{r["position"]:r for r in read(former)})
        return old[key]

    @wraps(capture_native)
    def capture(graph,*args,**kwargs):
        if attention.WIDTH in refs:
            refs[attention.WIDTH].clear()
        return capture_native(graph,*args,**kwargs)

    @wraps(mtp_native)
    def mtp(model,input_ids,positions,forward_batch,*args,**kwargs):
        nonlocal extend_ref,take_head,head_ref
        width=attention.WIDTH
        take_head=width in refs and torch.cuda.is_current_stream_capturing()
        try:
            result=mtp_native(model,input_ids,positions,forward_batch,*args,**kwargs)
            if take_head:
                assert head_ref is not None
                tensors=(result.next_token_logits,head_ref)
                if width==4 and forward_batch.forward_mode.is_draft_extend_v2():
                    extend_ref=tensors
                elif forward_batch.forward_mode.is_decode():
                    refs[width].append(tensors)
            return result
        finally:
            take_head=False
            head_ref=None

    @wraps(head_native)
    def head(module,input_ids,hidden_states,*args,**kwargs):
        nonlocal head_ref
        if take_head:
            head_ref=hidden_states
        return head_native(module,input_ids,hidden_states,*args,**kwargs)

    @wraps(sample_native)
    def sample(info,batch,logits,mask):
        predicted,length,indices=sample_native(info,batch,logits,mask)
        if active_teacher is not None:
            wanted=active_teacher["output"]
            n=len(wanted)
            assert int(length[0])==n,("archived acceptance changed",active_teacher,int(length[0]))
            assert indices[0,:n].tolist()==list(range(n))
            cell=predicted.reshape(-1)[:n]
            assert cell.tolist()==wanted,("archived committed tokens changed",active_teacher,cell.tolist())
            cell.copy_(cell.new_tensor(wanted))
        return predicted,length,indices

    def chosen(case,pos):
        if case["archived"]:
            return pos in points[case["key"]]
        j=cursor[case["key"]]
        return j<len(CUTS) and CUTS[j]<=pos

    def clone_tensors(obj):
        cloned=copy(obj)
        for name,value in vars(obj).items():
            if torch.is_tensor(value):
                setattr(cloned,name,value.clone())
        return cloned

    def draft_only(worker,batch,case,prefix,pos):
        """The proposal branch mutates only its own future MTP KV rows."""
        req,=batch.reqs
        rp=worker.req_to_token_pool
        loc=rp.req_to_token[int(batch.req_pool_indices[0])]
        future=loc[prefix:prefix+8].long().clone()
        sample_which=torch.linspace(0,prefix-1,9,device=future.device).long()
        history_slots=loc[sample_which].long().clone()
        assert future.numel()==8 and bool((future>0).all()) and future.unique().numel()==8
        assert not bool(torch.isin(future,loc[:prefix].long()).any())
        kv=worker.draft_worker.draft_runner.token_to_kv_pool
        buffers=kv.get_kv_buffer(control["extend"][4]["layer"])
        copies=[(t,t[future].clone(),t[history_slots].clone()) for t in buffers]
        state=(req.kv.kv_committed_len,req.kv.kv_allocated_len,req.decode_batch_idx,len(req.output_ids))
        fork=clone_tensors(batch)
        fork.spec_info=clone_tensors(batch.spec_info)
        control["apply"](worker,7)
        try:
            info=worker.draft_worker.draft(fork)
            candidates=info.draft_token.tolist()
            assert len(candidates)==8 and info.positions.tolist()==list(range(prefix,prefix+8))
            assert len(refs[8])==6
            graph=worker.draft_worker.cuda_graph_runner
            assert (graph.raw_bs,graph.bs)==(1,1)
            seed_logits,seed_hidden=ready.pop(case["key"])
            logits=torch.cat((seed_logits,*(a[0] for a in refs[8])))
            hidden=torch.cat((seed_hidden,*(a[1] for a in refs[8])))
            metrics=logits_metrics(logits)
            assert metrics[:,-1].long().tolist()==candidates[1:]
            stats=torch.stack((metrics[:,0],metrics[:,1],metrics[:,0]-metrics[:,1],metrics[:,2],
                metrics[:,3],metrics[:,5],metrics[:,0].clamp_min(1e-30).log(),metrics[:,4]),-1)
            top=logits.float().topk(8,-1)
            observation=dict(position=np.int32(pos),prefix=np.int32(prefix),
                candidates=np.asarray(candidates,dtype=np.int32),metrics=stats.cpu().numpy(),
                mtp_hidden=hidden.float().cpu().numpy(),top_ids=top.indices.cpu().numpy().astype(np.int32),
                top_logits=top.values.cpu().numpy(),log_partition=logits.float().logsumexp(-1).cpu().numpy())
        finally:
            for t,tail,check in copies:
                t[future]=tail
                assert torch.equal(t[history_slots],check)
            assert torch.equal(loc[prefix:prefix+8].long(),future)
            assert state==(req.kv.kv_committed_len,req.kv.kv_allocated_len,req.decode_batch_idx,len(req.output_ids))
            control["apply"](worker,3)
        if phase=="qual":
            snap=paired.Snapshot(torch,worker,batch,prefix,attention.LAYERS,control["extend"][4]["layer"],True)
            actual=control["branch"](worker,batch,snap,7)
            assert actual["candidates"]==candidates
            snap.restore()
            snap.check()
            control["apply"](worker,3)
            qualify.append(dict(case=case["key"],position=pos,candidates=candidates,
                                width=actual["graph_width"],restored=True,actual_accept=actual["accepted"]))
        return observation,candidates

    def timed(worker,batch,case,prefix,pos,expected):
        branch=control["branch"]
        snap=paired.Snapshot(torch,worker,batch,prefix,attention.LAYERS,control["extend"][4]["layer"],False)
        req,=batch.reqs
        stops=set(req.sampling_params.stop_token_ids or ()) | set(req.eos_token_ids or ())
        if req.tokenizer is not None:
            stops.update(req.tokenizer.additional_stop_token_ids or ())
            stops.add(req.tokenizer.eos_token_id)
        if case["group"] not in warmed:
            for k in DEPTHS:
                branch(worker,batch,snap,k)
            warmed.add(case["group"])
        rows=[]
        for rep in range(3):
            order=list(DEPTHS if rep%2==0 else reversed(DEPTHS))
            offset=(case["index"]+pos+2*rep)%len(order)
            for i,k in enumerate(order[offset:]+order[:offset]):
                row=branch(worker,batch,snap,k)
                row["output"],row["stop"]=paired.output_limit(row["raw_output"],CAP-pos,stops)
                row.update(repeat=rep,order=i)
                rows.append(row)
        widest=next(r["candidates"] for r in rows if r["k"]==7)
        assert widest==expected
        cache={}
        for row in rows:
            n=row["k"]+1
            force=tuple(row["candidates"]+widest[n:])
            if force not in cache:
                cache[force]=branch(worker,batch,snap,7,forced=list(force))["raw_output"]
            reference=cache[force][:n]
            row["reference_raw_output"]=reference
            row["reference_accepted"]=len(reference)-1
            row["reference_output"],row["reference_stop"]=paired.output_limit(reference,CAP-pos,stops)
        control["apply"](worker,3)
        snap.restore()
        snap.check()
        branches[case["key"]].append(dict(position=pos,prefix_kv_rows=prefix,rounds=rows,
            physical_ring=list(snap.initial_ring),snapshot_sha256=snap.sha256))
        return next(r["raw_output"] for r in rows if r["k"]==3)

    @wraps(native)
    def forward(worker,batch,*args,**kwargs):
        nonlocal active_teacher
        if not batch.forward_mode.is_decode() or len(batch.reqs)!=1:
            return native(worker,batch,*args,**kwargs)
        key=batch.reqs[0].rid
        case=cases.get(key)
        if case is None:
            return native(worker,batch,*args,**kwargs)
        assert worker.speculative_num_steps==3
        prefix=int(batch.seq_lens[0])
        pos=prefix-case["prompt_tokens"]+1
        teacher=old_rows(case)[0].get(pos) if case["archived"] else None
        if case["archived"] and teacher is None and pos>=case["archived_output_tokens"] and not chosen(case,pos):
            return native(worker,batch,*args,**kwargs)
        assert not case["archived"] or teacher is not None,(key,pos)
        tested=None
        if chosen(case,pos):
            observation,candidates=draft_only(worker,batch,case,prefix,pos)
            if case["archived"]:
                stable=next(r["candidates"] for r in old_rows(case)[1][pos]["rounds"] if r["k"]==7)
                observation["archived_candidate_match"]=np.bool_(stable==candidates)
            else:
                observation["archived_candidate_match"]=np.bool_(True)
                tested=timed(worker,batch,case,prefix,pos,candidates)
                while cursor[key]<len(CUTS) and CUTS[cursor[key]]<=pos:
                    cursor[key]+=1
            features[key].append(observation)
        active_teacher=teacher
        try:
            result=native(worker,batch,*args,**kwargs)
        finally:
            active_teacher=None
        moved=int(result.accept_lens[0])
        assert int(result.new_seq_lens[0])==prefix+moved
        sent=result.next_token_ids.reshape(-1)[:moved].tolist()
        assert teacher is None or (teacher["output"]==sent and teacher["accepted"]==moved-1)
        assert tested is None or tested==sent
        history[key].append(dict(position=pos,proposed=3,accepted=moved-1,committed=moved,output=sent))
        if chosen(case,pos+moved):
            assert extend_ref is not None and extend_ref[0].shape[0]==extend_ref[1].shape[0]==4
            ready[key]=tuple(value[moved-1:moved].clone() for value in extend_ref)
        return result

    @wraps(status_native)
    def status(owner,*args,**kwargs):
        value=status_native(owner,*args,**kwargs)
        for key,rows in history.items():
            write(output/"history"/f"{key}.json",rows)
        for key,rows in features.items():
            path=output/"features"/f"{key}.npz"
            tmp=path.with_suffix(".tmp")
            with tmp.open("wb") as stream:
                np.savez_compressed(stream,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
            tmp.replace(path)
        for key,rows in branches.items():
            write(output/"branches"/f"{key}.json",rows)
        if qualify:
            write(output/"qualification.json",qualify)
        ready.clear()
        history.clear()
        features.clear()
        branches.clear()
        return value

    EAGLEDraftCudaGraphRunner.capture_one_shape=capture
    Qwen3_5ForCausalLMMTP.forward=mtp
    LogitsProcessor.forward=head
    eagle_worker_common.eagle_sample=sample
    EAGLEWorkerV2.forward_batch_generation=forward
    Scheduler.get_internal_state=status


def request(engine,key,ids,cap):
    opt=dict(temperature=0,top_k=1,top_p=1.,sampling_seed=1,max_new_tokens=cap,ignore_eos=False,no_stop_trim=True)
    start=perf_counter()
    for packet in engine.generate(input_ids=ids,rid=key,sampling_params=opt,stream=True):
        pass
    meta=packet["meta_info"]
    assert meta["id"]==key and meta["prompt_tokens"]==len(ids)
    assert not meta.get("cached_tokens",0) and not meta.get("num_retractions",0)
    tokens=packet["output_ids"]
    assert len(tokens)==meta["completion_tokens"]
    return tokens,meta,perf_counter()-start


def main(args):
    import numpy as np
    import sglang
    import torch
    import triton
    from sglang.srt.server_args import ServerArgs

    root=Path(os.environ["MOTIVATION_ROOT"])
    out=args.output.resolve()
    for folder in ("features","history","receipts","branches"):
        (out/folder).mkdir(parents=True,exist_ok=True)
    plan=read(root/("new-test.json" if args.phase=="test" else "revisit.json"))
    if args.phase=="qual":
        plan["prompts"]=[min((p for p in plan["prompts"] if p["group"]==g),
                             key=lambda p:p["archived_output_tokens"]) for g in DATASETS]
        for p in plan["prompts"]:
            src=p["samples"]
            p["samples"]=[src[i] for i in sorted({0,len(src)//2,len(src)-1})]
    plan["prompts"].sort(key=lambda p:(p["role"]!="development",p["group"],p["key"]))
    write(out/"plan.json",plan)
    selected=plan["prompts"]
    archive=plan["archived_manifest"]
    tokens=read(root/"input-tokens.json")
    args0=archive["argv"]
    cap=int(args0[args0.index("--context-length")+1])
    gpu=torch.cuda.get_device_properties(0)
    assert torch.cuda.device_count()==1 and torch.cuda.get_device_capability()==(8,9)
    assert gpu.name==archive["gpu"] and "GPU-"+str(gpu.uuid).removeprefix("GPU-")==archive["gpu_uuid"]
    service=SimpleNamespace(config="B-Replay",eager=False,batch=1,mem_fraction=.94,port=33863,phase="speed")
    argv=runner.flags(service,root/"models/Qwen3.5-9B",cap,cap+32,4096)
    argv[argv.index("--speculative-num-steps")+1]="7"
    argv[argv.index("--speculative-num-draft-tokens")+1]="8"
    parser=ArgumentParser()
    ServerArgs.add_cli_args(parser)
    options=ServerArgs.from_cli_args(parser.parse_args(argv))
    manifest=dict(phase=args.phase,gpu=gpu.name,gpu_uuid=archive["gpu_uuid"],checkpoint=archive["model"],
                  argv=argv,sglang=sglang.__version__,torch=torch.__version__,cuda=torch.version.cuda,triton=triton.__version__,
                  plan_sha256=file_hash(out/"plan.json"),code_sha256=file_hash(Path(__file__)),
                  cuts=CUTS,stats=STATS,ring=16,branches=DEPTHS,repeats=3,reference_width=8,canonical_width=4)
    if (out/"manifest.json").exists():
        assert read(out/"manifest.json")==dict(manifest,cuts=list(CUTS),stats=list(STATS),branches=list(DEPTHS))
    else:
        write(out/"manifest.json",manifest)
    os.environ.update(EARLY_PHASE=args.phase,EARLY_OUTPUT=str(out),MOTIVATION_CONFIG="B-Replay")
    todo=[p for p in selected if not (out/"receipts"/f"{p['key']}.json").exists()]
    if todo:
        install()
        engine=sglang.Engine(server_args=options)
        try:
            props=engine.get_server_info()["internal_states"][0]["motivation"]
            assert props["periodic_replay"] and props["state_kv_dtype"]=="torch.bfloat16"
            assert props["ring_length"]==16 and props["buffers"]["temporal"]["dtype"]=="torch.float32"
            write(out/"physical.json",props)
            for g in DATASETS:
                request(engine,f"warm-{g}",read(root/"inputs"/f"{g}.json")["warm"][0]["input_ids"],32)
            for p in todo:
                key=p["key"]
                entry=tokens[key]
                ids=entry["input_ids"]
                assert entry["id"]==p["prompt_id"] and ids_hash(ids)==p["input_sha256"]
                results,meta,duration=request(engine,key,ids,CAP)
                engine.get_server_info()
                f=out/"features"/f"{key}.npz"
                h=out/"history"/f"{key}.json"
                b=out/"branches"/f"{key}.json"
                receipt=dict(key=key,input_sha256=p["input_sha256"],prompt_id=p["prompt_id"],output_ids=results,
                     output_sha256=ids_hash(results),output_tokens=len(results),stop=meta["finish_reason"],
                     wall_seconds=duration,prefixes=0,passed=True)
                if p["archived"]:
                    assert p["archived_output_sha256"]==receipt["output_sha256"] and p["archived_finish"]==receipt["stop"]["type"]
                if h.exists():
                    receipt["history_sha256"]=file_hash(h)
                if f.exists():
                    with np.load(f,allow_pickle=False) as buf:
                        positions=buf["position"].tolist()
                        assert len(set(positions))==len(positions) and min(positions)>=4
                        assert np.isfinite(buf["metrics"]).all() and np.isfinite(buf["mtp_hidden"]).all()
                        missed=int((~buf["archived_candidate_match"]).sum())
                    whole=results[:1]
                    for step in read(h):
                        assert len(whole)==step["position"]
                        whole.extend(step["output"])
                    assert whole[:len(results)]==results
                    if p["archived"]:
                        assert positions==[i["position"] for i in p["samples"]]
                        assert [ids_hash(ids+whole[:k]) for k in positions]==[i["prefix_sha256"] for i in p["samples"]]
                    receipt.update(prefixes=len(positions),feature_sha256=file_hash(f),archive_candidate_differences=missed)
                    if b.exists():
                        raw=read(b)
                        assert positions==[r["position"] for r in raw]
                        for t in raw:
                            j=t["position"]
                            region="outside_output" if j>=len(results) else ("edge" if len(results)-j<16 else "interior")
                            t.update(prefix_sha256=ids_hash(ids+whole[:j]),anchor=whole[j-1],region=region,
                                     distance_to_archived_stop=len(results)-j,cap_remaining=CAP-j)
                        write(b,raw)
                        receipt.update(round_timings=sum(len(t["rounds"]) for t in raw),branches_sha256=file_hash(b))
                elif p["archived"]:
                    raise RuntimeError(("archived prompt without capture",key))
                write(out/"receipts"/f"{key}.json",receipt)
                print("EARLY_CAPTURE",args.phase,key,receipt["prefixes"],len(results),
                      receipt.get("archive_candidate_differences",0),round(duration,2),flush=True)
        finally:
            engine.shutdown()
    receipts=[read(out/"receipts"/f"{p['key']}.json") for p in selected]
    assert all(p["passed"] for p in receipts)
    write(out/"complete.json",dict(phase=args.phase,prompts=len(receipts),prefixes=sum(p["prefixes"] for p in receipts),
          new_round_timings=sum(p.get("round_timings",0) for p in receipts),
          archive_candidate_differences=sum(p.get("archive_candidate_differences",0) for p in receipts),passed=True))


if __name__=="__mp_main__":
    install()
elif __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--phase",choices=("qual","revisit","test"),required=True)
    main(p.parse_args())
