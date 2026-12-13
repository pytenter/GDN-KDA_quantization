"""Capture the native NEXTN decision point after three genuine proposals."""

from argparse import ArgumentParser
from collections import defaultdict
from functools import wraps
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
import os

from plan import write
from prepare import CAP, DATASETS, DEPTHS, file_hash, ids_hash, read
import runner


CUTS=(4,12,24,44,72,112,172,264,404,620,950,1450,2220,3400)


def install():
    import numpy as np
    import torch
    from sglang.srt.layers.attention.linear.gdn_backend import GDNAttnBackend
    from sglang.srt.layers.logits_processor import LogitsProcessor
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.models.qwen3_5_mtp import Qwen3_5ForCausalLMMTP
    from sglang.srt.speculative import eagle_worker_common
    from sglang.srt.speculative.eagle_draft_cuda_graph_runner import EAGLEDraftCudaGraphRunner
    from sglang.srt.speculative.eagle_worker_v2 import EAGLEWorkerV2

    from features import logits_metrics
    import attention
    import paired
    import state_kernels
    from state_read import Ring, benchmark, errors

    torch.set_float32_matmul_precision("highest")
    root=Path(os.environ["MOTIVATION_ROOT"])
    phase=os.environ["READER_PHASE"]
    output=Path(os.environ["READER_OUTPUT"])
    plan=read(Path(os.environ["READER_PLAN"]))
    cases={p["key"]:p for p in plan["prompts"]}
    basis=np.load(root/"basis.npz",allow_pickle=False)
    device_basis={}
    pinned={}
    old_candidates={}
    old_root=root/"archive/results/dense"
    draft_refs={4:[],8:[]}
    extend_ref=None
    query_refs={}

    runner.install()
    control={}
    paired.install({"prompts":[]},output,phase=="qual",
                   runtime_factory=lambda apply,run_round,extend:control.update(
                       apply=apply,round=run_round,extend=extend))
    native_eagle=EAGLEWorkerV2.forward_batch_generation
    native_verify=EAGLEWorkerV2.verify
    native_sample=eagle_worker_common.eagle_sample
    native_status=Scheduler.get_internal_state
    native_gdn=GDNAttnBackend._replayssm_target_verify
    native_mtp=Qwen3_5ForCausalLMMTP.forward
    native_head=LogitsProcessor.forward
    native_draft_capture=EAGLEDraftCudaGraphRunner.capture_one_shape

    active=None
    svip_probe=None
    history=defaultdict(list)
    features=defaultdict(list)
    branches=defaultdict(list)
    cursor=defaultdict(int)
    ready={}
    warmed=set()
    ring=None
    proofs=[]
    fixture_keys=set()
    capture_head=False
    head_hidden=None

    @wraps(native_draft_capture)
    def capture(graph,*args,**kwargs):
        if attention.WIDTH in draft_refs:
            draft_refs[attention.WIDTH].clear()
        return native_draft_capture(graph,*args,**kwargs)

    @wraps(native_mtp)
    def mtp(model,input_ids,positions,forward_batch,*args,**kwargs):
        nonlocal extend_ref,capture_head,head_hidden
        width=attention.WIDTH
        collect_width=width==4 or (width==8 and phase in ("development","test"))
        capture_head=collect_width and torch.cuda.is_current_stream_capturing()
        try:
            result=native_mtp(model,input_ids,positions,forward_batch,*args,**kwargs)
            if not capture_head:
                return result
            refs=(result.next_token_logits,head_hidden)
            assert head_hidden is not None
            if width==4 and forward_batch.forward_mode.is_draft_extend_v2():
                extend_ref=refs
            elif forward_batch.forward_mode.is_decode():
                draft_refs[width].append(refs)
            return result
        finally:
            capture_head=False
            head_hidden=None

    @wraps(native_head)
    def head(module,input_ids,hidden_states,*args,**kwargs):
        nonlocal head_hidden
        if capture_head:
            head_hidden=hidden_states
        return native_head(module,input_ids,hidden_states,*args,**kwargs)

    @wraps(native_gdn)
    def gdn(backend,**params):
        result=native_gdn(backend,**params)
        if attention.WIDTH==4 and torch.cuda.is_current_stream_capturing():
            layer=params["layer"]
            query_refs[layer.layer_id]=params["query"].reshape(-1,layer.num_k_heads,layer.head_k_dim)
        return result

    def chosen(case,pos):
        if case["archived"]:
            return pos in samples[case["key"]]
        i=cursor[case["key"]]
        return i<len(CUTS) and CUTS[i]<=pos

    samples={p["key"]:{s["position"]:s for s in p["samples"]} for p in cases.values()}

    def trace(key):
        if key not in pinned:
            pinned[key]={r["position"]:r for r in read(old_root/"history"/f"{key}.json")}
            source=read(old_root/"prefixes"/f"{key}.json")
            old_candidates[key]={r["position"]:next(x["candidates"] for x in r["rounds"] if x["k"]==3)
                                 for r in source}
        return pinned[key]

    @wraps(native_sample)
    def sample(info,batch,logits,mask):
        predicted,length,indices=native_sample(info,batch,logits,mask)
        if active is not None and active["teacher"] is not None:
            # Pin the same committed path *before* the native state commit.
            # An incompatible native decision invalidates the archived replay.
            expected=active["teacher"]
            n=len(expected["output"])
            assert int(length[0])==n
            assert indices[0,:n].tolist()==list(range(n))
            old=predicted.reshape(-1)[:n]
            assert old.tolist()==expected["output"], ("archived-path drift",active["key"],active["position"])
            old.copy_(old.new_tensor(expected["output"]))
        return predicted,length,indices

    def record_cost(rr,key,pos,slot,key_basis,value_basis):
        # All paths are read-only on this real committed prefix.
        pair=(rr.nl-1,24)
        idx=rr.indices([pair])
        query=key_basis[:,:4].T.contiguous().unsqueeze(0)
        ref=rr.torch_reference(slot,*pair)
        dense,_=rr.read(slot,idx)
        want=dense@query.transpose(-1,-2)
        direct,norm=rr.read(slot,idx,query)
        torch.testing.assert_close(dense[0],ref,atol=4e-5,rtol=5e-4)
        torch.testing.assert_close(direct,want,atol=4e-5,rtol=5e-4)
        torch.testing.assert_close(norm.sum(1),dense.square().sum((1,2)),atol=2e-4,rtol=5e-5)
        stats=dict(key=key,position=pos,ring_count=int(rr.write[slot]),origin=int(rr.origin[slot]),
                   state_error=errors(ref,dense[0]),projection_error=errors(want,direct),
                   timings=[])
        if not any(x["key"]==key for x in proofs):
            for name,group in (
                ("all",None),
                ("one_layer",[(rr.nl-1,h) for h in range(rr.hv)]),
                ("eight_head",[(rr.nl-1,h) for h in range(0,rr.hv,4)]),
                ("four_head",[(rr.nl-1,h) for h in (0,8,16,24)]),
                ("two_head",[(rr.nl-1,h) for h in (8,24)]),
                ("one_head",[pair]),
            ):
                index=None if group is None else rr.indices(group)
                n=rr.nl*rr.hv if group is None else len(group)
                qq=query.expand(n,-1,-1).contiguous()
                def full():
                    material,_=rr.read(slot,index)
                    return value_basis.T@(material@qq.transpose(-1,-2)),material.square().mean((-1,-2)).sqrt()
                def fused():
                    y,rms=rr.read(slot,index,qq)
                    return value_basis.T@y,(rms.sum(1)/(rr.k*rr.v)).sqrt()
                refread,scale=full()
                readout,new_scale=fused()
                torch.testing.assert_close(refread,readout,atol=6e-5,rtol=5e-4)
                torch.testing.assert_close(scale,new_scale,atol=2e-5,rtol=5e-5)
                for mode,fun in (("materialized",full),("fused_direct",fused)):
                    stats["timings"].append(dict(layout=name,method=mode,heads=n,
                        checkpoint_bytes=n*rr.v*rr.k*4,output_bytes=n*32*4*4,
                        checkpoint_projection_flops=n*2*rr.v*rr.k*4,
                        ring_steps=int(rr.write[slot]),**benchmark(fun)))
        proofs.append(stats)

    @wraps(native_verify)
    def verify(worker,batch,*args,**kwargs):
        nonlocal ring
        if svip_probe is not None:
            assert active is None and worker.speculative_num_steps==7 and len(draft_refs[8])==6
            logits=torch.cat([svip_probe["seed"],*(x[0] for x in draft_refs[8])])
            stats=logits_metrics(logits)
            candidates=batch.spec_info.draft_token.tolist()
            assert stats[:,-1].long().tolist()==candidates[1:]
            svip_probe["entropy"]=stats[:,3].tolist()
            svip_probe["candidates"]=candidates
        if active is not None and active["capture"]:
            key,pos=active["key"],active["position"]
            record=ready.pop(key)
            assert record.pop("position")==pos and worker.speculative_num_steps==3
            assert len(draft_refs[4])==2 and extend_ref is not None
            info=batch.spec_info
            candidates=info.draft_token.tolist()
            assert len(candidates)==4 and info.positions.tolist()==list(range(active["prefix"],active["prefix"]+4))
            if active["teacher"] is not None:
                assert candidates==old_candidates[key][pos]
            draft_logits=torch.cat([record.pop("seed_logits"),*(x[0] for x in draft_refs[4])])
            draft_hidden=torch.cat([record.pop("seed_hidden"),*(x[1] for x in draft_refs[4])])
            assert draft_logits.shape[0]==draft_hidden.shape[0]==3
            draft_stats=logits_metrics(draft_logits)
            assert draft_stats[:, -1].long().tolist()==candidates[1:]
            top=draft_logits.float().topk(5,-1)
            draft=worker.draft_worker.draft_runner.model
            embedding,_=draft.get_embed_and_head()
            emb=embedding[torch.as_tensor(candidates[1:],device=embedding.device)]

            rp=worker.req_to_token_pool
            slot=int(rp.translate_mamba_indices(rp.get_mamba_indices(batch.req_pool_indices))[0])
            if ring is None:
                ring=Ring(rp.mamba_pool)
                assert ring.nl==len(query_refs)
                write(output/"layout.json",dict(
                    checkpoint_shape=list(ring.checkpoint.shape),checkpoint_stride=list(ring.checkpoint.stride()),
                    checkpoint_dtype=str(ring.checkpoint.dtype),heads=ring.hv,key_heads=ring.nk,
                    key_dim=ring.k,value_dim=ring.v,ring=ring.ring,model_layer_ids=sorted(query_refs),
                    buffer_shapes=[list(x.shape) for x in ring.buffers],
                ))
            if not device_basis:
                device_basis.update({k:torch.as_tensor(basis[k],device=embedding.device) for k in ("key","value")})
            kb,vb=device_basis["key"],device_basis["value"]
            q=record.pop("q")
            bank,rms,r2=ring.bank(slot,q,kb,vb)
            cpu=lambda t:t.detach().float().cpu().numpy()
            feat=dict(
                position=np.int32(pos),prefix=np.int32(active["prefix"]),
                candidates=np.asarray(candidates,dtype=np.int32),draft=cpu(draft_stats),
                draft_hidden=cpu(draft_hidden),draft_embedding=cpu(emb),
                draft_top_ids=top.indices.cpu().numpy().astype(np.int32),
                draft_top_logits=cpu(top.values),
                draft_log_partition=cpu(draft_logits.float().logsumexp(-1)),
                target_hidden=cpu(record.pop("target")),
                bank=cpu(bank),state_rms=cpu(rms),native_read=cpu(r2),
                ring=np.asarray([int(ring.write[slot]),int(ring.origin[slot])],dtype=np.int16),
            )
            if active["teacher"] is None:
                wp,base=map(int,feat["ring"])
                assert wp>=1
                cache=rp.mamba_pool.mamba_cache
                feat.update(exact=cpu(state_kernels.exact(cache,slot,base,wp,1)[0]),
                            cheap=cpu(state_kernels.cheap(cache,slot,base,wp,1)[0]))
            assert not record,record.keys()
            features[key].append(feat)
            if phase=="qual":
                record_cost(ring,key,pos,slot,kb,vb)
            if phase=="qual" and os.environ.get("READER_PROFILE_FIXTURE")=="1":
                group=cases[key]["group"]
                band="short" if feat["ring"][0]<=5 else "long"
                name=f"{group}-{band}"
                if name not in fixture_keys:
                    folder=output/"profile"
                    folder.mkdir(exist_ok=True)
                    target=folder/f"{name}.npz"
                    temp=target.with_suffix(".tmp")
                    with temp.open("wb") as stream:
                        np.savez(stream,checkpoint=cpu(ring.checkpoint[:,slot:slot+1]),
                            rawk=cpu(ring.buffers[0][:,slot:slot+1]),rawv=cpu(ring.buffers[1][:,slot:slot+1]),
                            gate=cpu(ring.buffers[2][:,slot:slot+1]),beta=cpu(ring.buffers[3][:,slot:slot+1]),
                            delta=cpu(rp.mamba_pool.mamba_cache.replayssm_d[:,slot:slot+1]),
                            ring=feat["ring"],key=key,position=pos,draft_logits=cpu(draft_logits),
                            draft_hidden=feat["draft_hidden"],draft_embedding=feat["draft_embedding"],
                            target_hidden=feat["target_hidden"],native_query=cpu(q))
                    temp.replace(target)
                    write(folder/f"{name}.json",dict(key=key,position=pos,sha256=file_hash(target)))
                    fixture_keys.add(name)
        return native_verify(worker,batch,*args,**kwargs)

    def timing_branches(worker,batch,case,prefix,pos):
        nonlocal svip_probe
        run=control["round"]
        snapshot=paired.Snapshot(torch,worker,batch,prefix,attention.LAYERS,
                                control["extend"][4]["layer"],False)
        req,=batch.reqs
        stops=set(req.sampling_params.stop_token_ids or ()) | set(req.eos_token_ids or ())
        if req.tokenizer is not None:
            stops.update(req.tokenizer.additional_stop_token_ids or ())
            stops.add(req.tokenizer.eos_token_id)
        if case["group"] not in warmed:
            for k in DEPTHS:
                run(worker,batch,snapshot,k)
            warmed.add(case["group"])
        rows=[]
        for rep in range(3):
            order=list(DEPTHS if rep%2==0 else reversed(DEPTHS))
            offset=(case["index"]+pos+2*rep)%len(order)
            for i,k in enumerate(order[offset:]+order[:offset]):
                row=run(worker,batch,snapshot,k)
                row["output"],row["stop"]=paired.output_limit(row["raw_output"],CAP-pos,stops)
                row.update(repeat=rep,order=i)
                rows.append(row)
        widest=next(r["candidates"] for r in rows if r["k"]==7)
        ref_cache={}
        for row in rows:
            n=row["k"]+1
            force=tuple(row["candidates"]+widest[n:])
            if force not in ref_cache:
                ref_cache[force]=run(worker,batch,snapshot,7,forced=list(force))["raw_output"]
            reference=ref_cache[force][:n]
            row["reference_raw_output"]=reference
            row["reference_accepted"]=len(reference)-1
            row["reference_output"],row["reference_stop"]=paired.output_limit(reference,CAP-pos,stops)
        # Separate, untimed logit observations of a continuation. Only the
        # sequential SVIP comparator gets these; the after-three probe never does.
        svip_probe={"seed":ready[case["key"]]["seed_logits"]}
        try:
            proof=run(worker,batch,snapshot,7)
            assert svip_probe["candidates"]==proof["candidates"]
            entropy=svip_probe["entropy"]
        finally:
            svip_probe=None
        control["apply"](worker,3)
        snapshot.restore()
        snapshot.check()
        branches[case["key"]].append(dict(position=pos,prefix_kv_rows=prefix,rounds=rows,
             physical_ring=list(snapshot.initial_ring),snapshot_sha256=snapshot.sha256,
             svip_continuation_entropy=entropy))
        return next(r for r in rows if r["k"]==3)["raw_output"]

    @wraps(native_eagle)
    def forward(worker,batch,*args,**kwargs):
        nonlocal active
        if not batch.forward_mode.is_decode() or len(batch.reqs)!=1:
            return native_eagle(worker,batch,*args,**kwargs)
        key=batch.reqs[0].rid
        case=cases.get(key)
        if case is None:
            return native_eagle(worker,batch,*args,**kwargs)
        assert worker.speculative_num_steps==3
        prefix=int(batch.seq_lens[0])
        position=prefix-case["prompt_tokens"]+1
        if case["archived"] and position>=case["archived_output_tokens"]:
            return native_eagle(worker,batch,*args,**kwargs)
        requested=chosen(case,position)
        teacher=trace(key).get(position) if case["archived"] else None
        assert not case["archived"] or teacher is not None
        benchmark_path=None
        if requested and not case["archived"]:
            benchmark_path=timing_branches(worker,batch,case,prefix,position)
            while cursor[key]<len(CUTS) and CUTS[cursor[key]]<=position:
                cursor[key]+=1
        active=dict(key=key,prefix=prefix,position=position,teacher=teacher,capture=requested)
        try:
            out=native_eagle(worker,batch,*args,**kwargs)
        finally:
            active=None
        moved=int(out.accept_lens[0])
        assert int(out.new_seq_lens[0])==prefix+moved
        sent=out.next_token_ids.reshape(-1)[:moved].tolist()
        if teacher is not None:
            assert sent==teacher["output"] and teacher["accepted"]==moved-1
        if benchmark_path is not None:
            assert benchmark_path==sent
        history[key].append(dict(position=position,proposed=3,accepted=moved-1,committed=moved,output=sent))
        if chosen(case,position+moved):
            assert extend_ref is not None and query_refs
            seed_logits,seed_hidden=extend_ref
            assert seed_logits.shape[0]==seed_hidden.shape[0]==4
            x=out.logits_output.hidden_states
            assert x is not None and x.shape[0]>=moved
            ready[key]=dict(position=position+moved,
                seed_logits=seed_logits[moved-1:moved].clone(),seed_hidden=seed_hidden[moved-1:moved].clone(),
                target=x[moved-1].clone(),q=torch.stack([z[moved-1] for _,z in sorted(query_refs.items())]))
        return out

    @wraps(native_status)
    def status(owner,*args,**kwargs):
        ret=native_status(owner,*args,**kwargs)
        for key,rows in history.items():
            write(output/"history"/f"{key}.json",rows)
        for key,rows in features.items():
            target=output/"features"/f"{key}.npz"
            temp=target.with_suffix(".tmp")
            with temp.open("wb") as stream:
                np.savez(stream,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
            temp.replace(target)
        for key,rows in branches.items():
            write(output/"branches"/f"{key}.json",rows)
        if proofs:
            write(output/"qualification.json",proofs)
        ready.clear()
        history.clear()
        features.clear()
        branches.clear()
        return ret

    EAGLEDraftCudaGraphRunner.capture_one_shape=capture
    Qwen3_5ForCausalLMMTP.forward=mtp
    LogitsProcessor.forward=head
    GDNAttnBackend._replayssm_target_verify=gdn
    EAGLEWorkerV2.verify=verify
    eagle_worker_common.eagle_sample=sample
    EAGLEWorkerV2.forward_batch_generation=forward
    Scheduler.get_internal_state=status


def generate(engine,key,input_ids,cap):
    options=dict(temperature=0,top_k=1,top_p=1.,sampling_seed=1,
                 max_new_tokens=cap,ignore_eos=False,no_stop_trim=True)
    start=perf_counter()
    for packet in engine.generate(input_ids=input_ids,rid=key,sampling_params=options,stream=True):
        pass
    meta=packet["meta_info"]
    assert meta["id"]==key and meta["prompt_tokens"]==len(input_ids)
    assert meta.get("cached_tokens",0)==meta.get("num_retractions",0)==0
    ids=packet["output_ids"]
    assert meta["completion_tokens"]==len(ids)
    return ids,meta,perf_counter()-start


def run(args):
    import sglang
    import torch
    import triton
    import numpy as np
    from sglang.srt.server_args import ServerArgs

    root=Path(os.environ["MOTIVATION_ROOT"])
    output=args.output.resolve()
    for d in ("receipts","features","history","branches"):
        (output/d).mkdir(exist_ok=True,parents=True)
    planfile=root/("original-plan.json" if args.phase in ("qual","archived") else f"added-{args.phase}.json")
    plan=read(planfile)
    if args.phase=="qual":
        plan["prompts"]=[min((r for r in plan["prompts"] if r["group"]==g),
                             key=lambda r:r["archived_output_tokens"]) for g in DATASETS]
        for p in plan["prompts"]:
            points=p["samples"]
            p["samples"]=points
    write(output/"plan.json",plan)
    archive,items=plan["archived_manifest"],plan["prompts"]
    inputs={g:read(root/"inputs"/f"{g}.json") for g in DATASETS}
    old_held=read(root/"archive/holdout-inputs.json")["cases"]
    additional=read(root/"added-inputs.json")
    props=torch.cuda.get_device_properties(0)
    assert props.name==archive["gpu"]=="NVIDIA GeForce RTX 4090"
    assert torch.cuda.device_count()==1 and torch.cuda.get_device_capability()==(8,9)
    assert "GPU-"+str(props.uuid).removeprefix("GPU-")==archive["gpu_uuid"]
    capacity=int(archive["argv"][archive["argv"].index("--context-length")+1])
    flags=SimpleNamespace(config="B-Replay",eager=False,batch=1,mem_fraction=.94,port=33794,phase="speed")
    argv=runner.flags(flags,root/"models/Qwen3.5-9B",capacity,capacity+32,4096)
    argv[argv.index("--speculative-num-steps")+1]="7"
    argv[argv.index("--speculative-num-draft-tokens")+1]="8"
    parser=ArgumentParser()
    ServerArgs.add_cli_args(parser)
    parsed=ServerArgs.from_cli_args(parser.parse_args(argv))
    manifest=dict(phase=args.phase,gpu=props.name,gpu_uuid=archive["gpu_uuid"],checkpoint=archive["model"],
        argv=argv,sglang=sglang.__version__,triton=triton.__version__,torch=torch.__version__,cuda=torch.version.cuda,
        plan_sha256=file_hash(output/"plan.json"),basis_sha256=file_hash(root/"basis.npz"),decision_after_drafts=3,
        physical_state="FP32 V by K, exact committed ring reconstituted before any current verify",
        archived_semantics="frozen committed trace pinned before native commit",variants=[3,4,5,6,7],
        reference_width=8,canonical_width=4,sampling_seed=1,draft_graphs=True,replay_ring=16,
        entrypoint_sha256=file_hash(Path(__file__)))
    if (output/"manifest.json").exists():
        assert manifest==read(output/"manifest.json")
    else:
        write(output/"manifest.json",manifest)
    os.environ.update(MOTIVATION_CONFIG="B-Replay",READER_PHASE=args.phase,
                      READER_OUTPUT=str(output),READER_PLAN=str(output/"plan.json"))
    todo=[p for p in items if not (output/"receipts"/f"{p['key']}.json").exists()]
    if todo:
        install()
        engine=sglang.Engine(server_args=parsed)
        try:
            physical=engine.get_server_info()["internal_states"][0]["motivation"]
            assert physical["periodic_replay"] and physical["ring_length"]==16 and not physical["snapshot"]
            assert physical["buffers"]["temporal"]["dtype"]=="torch.float32"
            assert physical["state_kv_dtype"]=="torch.bfloat16"
            write(output/"physical.json",physical)
            for g in DATASETS:
                generate(engine,f"warm-{g}",inputs[g]["warm"][0]["input_ids"],32)
            for p in todo:
                key=p["key"]
                if not p["archived"]:
                    case=additional[key]
                elif p["role"]=="historical":
                    case=old_held[key]
                else:
                    case=inputs[p["group"]]["cases"][p["index"]]
                ids=case["input_ids"]
                assert case["id"]==p["prompt_id"] and ids_hash(ids)==p["input_sha256"]
                tokens,info,elapsed=generate(engine,key,ids,CAP)
                engine.get_server_info()
                feature=output/"features"/f"{key}.npz"
                hist=output/"history"/f"{key}.json"
                timing=output/"branches"/f"{key}.json"
                record=dict(key=key,prompt_id=p["prompt_id"],input_sha256=p["input_sha256"],
                    output_sha256=ids_hash(tokens),output_ids=tokens,output_tokens=len(tokens),
                    stop=info["finish_reason"],seconds=elapsed,passed=True,prefixes=0)
                if p["archived"]:
                    assert record["output_sha256"]==p["archived_output_sha256"]
                    assert record["stop"]["type"]==p["archived_finish"]
                if hist.exists():
                    record["history_sha256"]=file_hash(hist)
                if feature.exists():
                    with np.load(feature,allow_pickle=False) as groups:
                        pos=groups["position"].tolist()
                        assert len(pos)==len(set(pos)) and min(pos)>=4
                        assert np.isfinite(groups["bank"]).all()
                    if p["archived"]:
                        assert all(0<k<len(tokens) for k in pos)
                        assert pos==[r["position"] for r in p["samples"]]
                        assert [ids_hash(ids+tokens[:k]) for k in pos]==[r["prefix_sha256"] for r in p["samples"]]
                    record.update(prefixes=len(pos),feature_sha256=file_hash(feature))
                    if timing.exists():
                        rows=read(timing)
                        assert [r["position"] for r in rows]==pos
                        full=tokens[:1]
                        for step in read(hist):
                            assert len(full)==step["position"]
                            full.extend(step["output"])
                        assert full[:len(tokens)]==tokens
                        for row in rows:
                            i=row["position"]
                            region="outside_output" if i>=len(tokens) else ("edge" if len(tokens)-i<16 else "interior")
                            row.update(prefix_sha256=ids_hash(ids+full[:i]),anchor=full[i-1],region=region,
                                distance_to_archived_stop=len(tokens)-i,cap_remaining=CAP-i)
                        write(timing,rows)
                        record.update(round_timings=sum(len(r["rounds"]) for r in rows),
                                      branches_sha256=file_hash(timing))
                elif p["archived"]:
                    raise RuntimeError(("missing original prefixes",key))
                write(output/"receipts"/f"{key}.json",record)
                print("READER_PROMPT",args.phase,key,record["prefixes"],len(tokens),round(elapsed,2),flush=True)
        finally:
            engine.shutdown()
    receipts=[read(output/"receipts"/f"{r['key']}.json") for r in items]
    assert all(r["passed"] for r in receipts)
    write(output/"complete.json",dict(phase=args.phase,prompts=len(receipts),prefixes=sum(r["prefixes"] for r in receipts),
         new_round_timings=sum(r.get("round_timings",0) for r in receipts),passed=True))


if __name__=="__mp_main__":
    install()
elif __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("output",type=Path)
    cli.add_argument("--phase",choices=("qual","archived","development","test"),required=True)
    run(cli.parse_args())
