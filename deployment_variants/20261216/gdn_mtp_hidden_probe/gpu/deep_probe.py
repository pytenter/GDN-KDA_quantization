"""Probe short and long MTP chains on authenticated development prefixes."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from functools import wraps
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
import os

import attention
import paired_deep
import runner
from collect_early import request
from plan import write
from prepare import CAP, DATASETS, file_hash, ids_hash, read


def select(plan):
    return read(Path(os.environ["MOTIVATION_ROOT"])/os.environ["HP_PLAN"])


def install():
    import torch
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.models.qwen3_5_mtp import Qwen3_5ForCausalLMMTP
    from sglang.srt.speculative import eagle_worker_common
    from sglang.srt.speculative.eagle_draft_cuda_graph_runner import EAGLEDraftCudaGraphRunner
    from sglang.srt.speculative.eagle_worker_v2 import EAGLEWorkerV2

    root = Path(os.environ["MOTIVATION_ROOT"])
    out = Path(os.environ["DEPTH_OUT"])
    manifest = read(out/"manifest.json")
    ring = manifest["ring"]
    depths = manifest["depths"]
    width = max(depths)+1
    cases = {p["key"]: p for p in read(out/"plan.json")}
    positions = {p["key"]: {s["position"]: s for s in p["samples"]} for p in cases.values()}
    stage2=False
    old_sigs=read(root/"old_sigs.json")
    control = {}
    runner.install()
    paired_deep.install(out, True, depths=depths, ring_length=ring,
        runtime_factory=lambda apply, branch, extend: control.update(apply=apply, branch=branch, extend=extend))
    base = EAGLEWorkerV2.forward_batch_generation
    old_status = Scheduler.get_internal_state
    sample = eagle_worker_common.eagle_sample
    mtp = Qwen3_5ForCausalLMMTP.forward
    capture = EAGLEDraftCudaGraphRunner.capture_one_shape
    from probe import Reader
    reader=Reader(torch,out)
    references = []
    seed_output = None
    teachers = {}
    issued = defaultdict(list)
    traces = defaultdict(list)
    seeds = {}
    overrides = defaultdict(list)
    active = None
    warmed = set()

    @wraps(capture)
    def capture_max(self,*args,**kwargs):
        if attention.WIDTH == width:
            references.clear();reader.layers.clear()
        return capture(self,*args,**kwargs)

    @wraps(mtp)
    def capture_logits(self,ids,pos,frame,*args,**kwargs):
        nonlocal seed_output
        stage=0
        if torch.cuda.is_current_stream_capturing():
            if attention.WIDTH==4 and frame.forward_mode.is_draft_extend_v2():stage=1
            if attention.WIDTH==width and frame.forward_mode.is_decode():stage=2
        output=reader.forward(mtp,self,ids,pos,frame,stage,args,kwargs)
        if torch.cuda.is_current_stream_capturing():
            if attention.WIDTH == 4 and frame.forward_mode.is_draft_extend_v2():
                seed_output = output.next_token_logits
            if attention.WIDTH == width and frame.forward_mode.is_decode():
                references.append(output.next_token_logits)
        return output

    @wraps(sample)
    def keep_archived(info,batch,logits,mask):
        predicted, length, indices = sample(info,batch,logits,mask)
        if active is None:
            return predicted, length, indices
        key, position, archived = active
        wanted = archived["output"]
        n = len(wanted)
        got_count = int(length[0])
        got = predicted.reshape(-1)[:got_count].tolist()
        if got_count != n or got != wanted:
            assert 1<=n<=4 and predicted.numel()>=n
            overrides[key].append(dict(position=position,native=got,forced=wanted))
            target = predicted.reshape(-1)
            target[:n].copy_(target.new_tensor(wanted))
            length.fill_(n)
            indices.fill_(-1)
            indices[0,:n].copy_(indices.new_tensor(list(range(n))))
        return predicted, length, indices

    validate = EAGLEWorkerV2.verify

    @wraps(validate)
    def teacher_chain(self,batch,*args,**kwargs):
        if active is not None:
            key, position, archived = active
            draft = batch.spec_info.draft_token
            prefix = archived["output"][:-1]
            if len(prefix) and draft[1:len(prefix)+1].tolist()!=prefix:
                assert len(prefix)<=3
                overrides[key].append(dict(position=position,native_candidates=draft.tolist(),forced_prefix=prefix))
                draft[1:len(prefix)+1].copy_(draft.new_tensor(prefix))
        return validate(self,batch,*args,**kwargs)

    def archived_rows(case):
        key = case["key"]
        if key not in teachers:
            path = root/"previous/results"/case["source_split"]/"history"/f"{key}.json"
            assert file_hash(path)==case["old_history_sha256"]
            teachers[key] = {h["position"]: h for h in read(path)}
        return teachers[key]

    @wraps(base)
    def round_forward(self,batch,*args,**kwargs):
        nonlocal active,stage2,cases,positions
        if not stage2 and (out/'gate.json').exists():
            cases={p["key"]:p for p in read(root/"cases.json")}
            positions={p["key"]:{s["position"]:s for s in p["samples"]} for p in cases.values()}
            stage2=True
        if not batch.forward_mode.is_decode() or len(batch.reqs)!=1:
            return base(self,batch,*args,**kwargs)
        req, = batch.reqs
        key = req.rid
        if key not in cases:
            return base(self,batch,*args,**kwargs)
        case=cases[key]
        prefix = int(batch.seq_lens[0])
        position = prefix-case["prompt_tokens"]+1
        archived = archived_rows(case).get(position)
        if archived is None and position >= case["archived_output_tokens"]:
            return base(self,batch,*args,**kwargs)
        assert archived is not None, (key,position)
        if not issued[key]:
            assert position==1
            prompt_ids=list(req.origin_input_ids)
            assert ids_hash(prompt_ids)==case["input_sha256"] and len(prompt_ids)==case["prompt_tokens"]
            issued[key].append(int(batch.spec_info.bonus_tokens[0]))
        assert len(issued[key])==position,(key,position,len(issued[key]))
        assert issued[key][-1]==int(batch.spec_info.bonus_tokens[0])
        if position in positions[key]:
            spec = positions[key][position]
            assert batch.spec_info.bonus_tokens.tolist()==[spec["anchor"]]
            # The overlap scheduler can still be publishing its last round.
            # Check the prefix from actual device outputs already consumed here.
            assert ids_hash(list(req.origin_input_ids)+issued[key])==spec["prefix_sha256"]
            pool = self.req_to_token_pool
            slot = int(pool.translate_mamba_indices(pool.get_mamba_indices(batch.req_pool_indices))[0])
            wp = int(pool.mamba_pool.replayssm_write_pos[slot])
            flush = bool(pool.mamba_pool.replayssm_is_flush[slot])
            if not flush and wp+width>ring:
                # Use native early fold at this fork only. No future token enters the checkpoint.
                pool.mamba_pool.replayssm_is_flush[slot].fill_(1)
            if not flush and wp+width>ring:
                assert bool(pool.mamba_pool.replayssm_is_flush[slot])
            if position in positions[key]:
                snap = paired_deep.Snapshot(torch,self,batch,prefix,attention.LAYERS,control["extend"][4]["layer"],
                                              os.environ.get("SMOKE")=="1" and not traces[key],width,ring)
                branch = control["branch"]
                if case["group"] not in warmed:
                    for k in depths:
                        branch(self,batch,snap,k)
                    warmed.add(case["group"])
                # Read the vocabulary tensors immediately after draft. The
                # target and extend graphs can reuse their CUDA graph pool.
                from copy import copy
                from features import logits_metrics
                def forkobj(obj):
                    b=copy(obj)
                    for field,v in vars(obj).items():
                        if torch.is_tensor(v):setattr(b,field,v.clone())
                    return b
                snap.restore()
                trial=forkobj(batch)
                trial.spec_info=forkobj(batch.spec_info)
                control["apply"](self,width-1)
                preview=self.draft_worker.draft(trial)
                preview_ids=preview.draft_token.tolist()
                assert preview.positions.tolist()==list(range(prefix,prefix+width))
                scores=torch.cat((seeds[key],*references)).float()
                pred=scores.argmax(-1).tolist()
                if pred!=preview_ids[1:]:
                    write(out/"first-logit-error.json",dict(key=key,pos=position,
                          pred=pred,preview=preview_ids,seed=trial.spec_info.topk_index.tolist(),
                          refs=[r.data_ptr() for r in references]))
                    raise AssertionError((pred,preview_ids))
                hp=reader.export(key,prefix,preview_ids,scores,spec,case)
                z=logits_metrics(scores)
                stats=torch.stack((z[:,0],z[:,1],z[:,0]-z[:,1],z[:,2],z[:,3],z[:,5],
                                   z[:,0].clamp_min(1e-30).log(),z[:,4]),-1).tolist()
                max_logits=[x[6] for x in stats]
                snap.restore()
                rows = []
                fresh=stage2 and snap.sha256!=old_sigs[spec['prefix_sha256']]
                for rep in range(3 if fresh else int(os.environ["HP_REPS"])):
                    order=depths if rep%2==0 else depths[::-1]
                    if stage2 and not fresh:order=[15]
                    turn=(case["index"]+position+3*rep)%len(order)
                    for i,k in enumerate(order[turn:]+order[:turn]):
                        row=branch(self,batch,snap,k)
                        row.update(repeat=rep,order=i)
                        rows.append(row)
                        if k==width-1: assert row["candidates"]==preview_ids
                widest=next(r["candidates"] for r in rows if r["k"]==width-1)
                lookup={}
                for row in rows:
                    k=row["k"]
                    force=tuple(row["candidates"]+widest[k+1:])
                    if stage2 and not fresh:continue
                    if force not in lookup:
                        lookup[force]=branch(self,batch,snap,width-1,forced=list(force))["raw_output"]
                    row["reference_raw_output"]=lookup[force][:k+1]
                control["apply"](self,3)
                snap.restore()
                snap.check()
                pool.mamba_pool.replayssm_is_flush[slot].fill_(int(flush))
                traces[key].append(dict(natural_flush=flush,wp=wp,position=position,hash=spec["prefix_sha256"],physical_ring=snap.initial_ring,
                                        hp=hp,snapshot=snap.sha256,rows=rows,draft_logp=max_logits,metrics=stats))
        active=key,position,archived
        try:
            value=base(self,batch,*args,**kwargs)
        finally:
            active=None
        n=int(value.accept_lens[0])
        output=value.next_token_ids.reshape(-1)[:n].tolist()
        assert n==len(archived["output"]) and output==archived["output"]
        issued[key].extend(output)
        if position+n in positions[key]:
            reader.remember(key,n)
            seeds[key]=seed_output[n-1:n].clone()
        return value

    @wraps(old_status)
    def export(self,*args,**kwargs):
        value=old_status(self,*args,**kwargs)
        for key, rows in traces.items():
            write(out/"prefixes"/f"{key}.json",rows)
            write(out/"teacher-overrides"/f"{key}.json",overrides[key])
            issued.pop(key,None)
        traces.clear()
        overrides.clear()
        return value

    EAGLEDraftCudaGraphRunner.capture_one_shape=capture_max
    Qwen3_5ForCausalLMMTP.forward=capture_logits
    EAGLEWorkerV2.verify=teacher_chain
    EAGLEWorkerV2.forward_batch_generation=round_forward
    Scheduler.get_internal_state=export
    eagle_worker_common.eagle_sample=keep_archived


def main(args):
    import sglang
    import torch
    from sglang.srt.server_args import ServerArgs

    root=Path(os.environ["MOTIVATION_ROOT"])
    out=args.output.resolve()
    for d in ("prefixes","teacher-overrides","receipts"):
        (out/d).mkdir(parents=True,exist_ok=True)
    plan=read(root/"revisit.json")
    cases=select(plan)
    tokens=read(root/"input-tokens.json")
    reference=plan["archived_manifest"]
    gpu=torch.cuda.get_device_properties(0)
    assert torch.cuda.device_count()==1 and gpu.name==reference["gpu"]
    assert "GPU-"+str(gpu.uuid).removeprefix("GPU-")==os.environ["MOTIVATION_GPU"]
    cap=int(reference["argv"][reference["argv"].index("--context-length")+1])
    service=SimpleNamespace(config="B-Replay",eager=False,batch=1,mem_fraction=.94,port=34791,phase="speed")
    argv=runner.flags(service,root/"models/Qwen3.5-9B",cap,cap+32,4096)
    depths=list(range(1,8)) if args.ring==16 else list(range(1,16))
    for flag,number in (("--linear-replayssm-cache-len",args.ring),
                        ("--speculative-num-steps",depths[-1]),("--speculative-num-draft-tokens",depths[-1]+1)):
        argv[argv.index(flag)+1]=str(number)
    manifest=dict(capture=int(os.environ["HP_CAPTURE"]),repeats=int(os.environ["HP_REPS"]),profile=os.environ.get("EXT_PROFILE")=="1",ring=args.ring,depths=depths,argv=argv,gpu=gpu.name,gpu_uuid=os.environ["MOTIVATION_GPU"],source_gpu=reference["gpu_uuid"],
                  checkpoint=reference["model"],torch=torch.__version__,sglang=sglang.__version__,
                  code_sha256=file_hash(Path(__file__)),paired_sha256=file_hash(Path(paired_deep.__file__)))
    if (out/"manifest.json").exists():
        assert read(out/"manifest.json")==manifest and read(out/"plan.json")==cases
    else:
        write(out/"manifest.json",manifest)
        write(out/"plan.json",cases)
    parser=ArgumentParser()
    ServerArgs.add_cli_args(parser)
    os.environ.update(DEPTH_OUT=str(out),MOTIVATION_CONFIG="B-Replay")
    install()
    engine=sglang.Engine(server_args=ServerArgs.from_cli_args(parser.parse_args(argv)))
    try:
        props=engine.get_server_info()["internal_states"][0]["motivation"]
        assert props["ring_length"]==args.ring and props["buffers"]["temporal"]["dtype"]=="torch.float32"
        write(out/"physical.json",props)
        from phase import qualify
        for pass_id in range(2 if out.name.startswith("qb") else 1):
          if pass_id:
            import shutil
            audit=qualify(root,out)
            write(out/'gate.json',audit)
            print('GATE-PASS',audit,flush=True)
            for sub in ('prefixes','teacher-overrides','receipts','vectors'):
                (out/'qual').mkdir(exist_ok=True)
                shutil.move(out/sub,out/'qual'/sub)
                (out/sub).mkdir()
            cases=read(root/'cases.json')
            write(out/'pilot.json',cases)
          for case in cases:
            key=case["key"]
            fp=out/"receipts"/f"{key}.json"
            if fp.exists():
                receipt=read(fp)
                assert receipt["prefix_sha256"]==file_hash(out/"prefixes"/fp.name)
                assert receipt["teacher_sha256"]==file_hash(out/"teacher-overrides"/fp.name)
                assert receipt["compared"]==len(case["samples"])
                continue
            ids=tokens[key]["input_ids"]
            assert ids_hash(ids)==case["input_sha256"]
            end=case["samples"][-1]["position"]
            results,meta,seconds=request(engine,key,ids,min(CAP,end+12))
            engine.get_server_info()
            archive=read(root/"previous/results"/case["source_split"]/"receipts"/f"{key}.json")
            expected=archive["output_ids"][:len(results)]
            assert results==expected and len(results)>end
            path=out/"prefixes"/f"{key}.json"
            extra=out/"teacher-overrides"/f"{key}.json"
            rows=read(path)
            assert [r["hash"] for r in rows]==[x["prefix_sha256"] for x in case["samples"]]
            receipt=dict(key=key,group=case["group"],observations=len(rows),compared=sum("rows" in r for r in rows),
                         ring=args.ring,prefix_sha256=file_hash(path),teacher_sha256=file_hash(extra),
                         teacher_changes=len(read(extra)),seconds=seconds,output_sha256=ids_hash(results),
                         stop=meta["finish_reason"])
            write(fp,receipt)
            print("EARLY_DEPTH",args.ring,key,receipt["compared"],receipt["teacher_changes"],flush=True)
    finally:
        engine.shutdown()
    assert len(list((out/"receipts").glob("*.json"))) == len(cases)
    write(out/"complete.json",dict(passed=True,prompts=len(cases),ring=args.ring))


if __name__=="__mp_main__":
    install()
elif __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--ring",type=int,choices=(16,32),required=True)
    main(parser.parse_args())
