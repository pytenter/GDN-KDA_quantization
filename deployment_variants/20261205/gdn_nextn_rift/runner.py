"""One fresh SGLang engine with an ordinary target oracle, a GPU test or a formal block."""
import argparse
import os
import sys
import time
from pathlib import Path
from panel import (CANON,CODE,EARLIER,GDN,GPU,MODEL,PROTOCOL,PROTO_SHA,RELEASE,ROOT,RUNTIME,
                   SLOT,STAGE,STOPS,STUDY,read,save,sha,tokens_sha,unit,utc,verified)


def install():
    if GDN:
        sys.path[:0]=[str(CODE),str(RELEASE),str(CANON)]
        import qwen_hooks
        qwen_hooks.install()
    else:
        # Only D changes. B and C keep the exact earlier qualified runners.
        paths=[str(EARLIER/"code"),str(RELEASE),str(STUDY/"control"),str(STUDY/"gpu2")]
        if os.environ["RIFT_ARM"]=="D": paths.insert(0,str(CODE))
        sys.path[:0]=paths
        import hooks
        hooks.install()


def arguments(arm, gate):
    cfg=read(RUNTIME)
    if GDN:
        args=list(cfg["args"])
        model=cfg["checkpoint"]
        assert cfg["gpu"]==GPU and Path(model).resolve()==(STUDY/"models/Qwen3.5-9B").resolve()
        args+=["--enable-deterministic-inference"]
        draft=model
    else:
        args=list(cfg["common_server_args"])+["--model-path",cfg["checkpoint"],"--host","127.0.0.1","--port","31780"]
        model=cfg["checkpoint"]; draft=str(STAGE/"draft-ling/draft-view")
    for key,value in (("--port",str(31850+(0 if GDN else int(SLOT)))),
                      ("--context-length",str(6144 if gate else (82432 if GDN else 180224))),
                      ("--max-total-tokens",str(6144 if gate else (82432 if GDN else 180224)))):
        args[args.index(key)+1]=value
    args+=["--chunked-prefill-size","-1","--max-prefill-tokens","4096","--stream-interval","64"]
    if arm!="A":
        args+=["--speculative-algorithm","NEXTN","--speculative-draft-model-path",draft,
               "--speculative-num-steps","3","--speculative-eagle-topk","1","--speculative-num-draft-tokens","4",
               "--speculative-accept-threshold-single","1.0","--speculative-accept-threshold-acc","1.0"]
    return args,model


def generate(engine,ids,cap,seed,arm,protocol,progress=None,greedy=False,ignore=False):
    s=protocol["sampler"]
    params=dict(max_new_tokens=cap,sampling_seed=seed,temperature=0. if greedy else s["temperature"],
                top_k=s["top_k"],top_p=s["top_p"],repetition_penalty=s.get("repetition_penalty",1.),
                presence_penalty=0. if greedy else s.get("presence_penalty",0.),
                stop_token_ids=STOPS,ignore_eos=ignore,no_stop_trim=True)
    t=time.monotonic(); first=None; last=None; report=1
    for item in engine.generate(input_ids=ids,sampling_params=params,stream=True):
        now=time.monotonic(); count=item["meta_info"]["completion_tokens"]
        if first is None and count: first=(now-t,count)
        if progress and count>=report:
            save(progress,dict(tokens=count,elapsed_seconds=now-t,updated=utc()))
            report=(count//512+1)*512
        last=item
    elapsed=time.monotonic()-t
    assert first and last is not None
    meta=last["meta_info"]; tokens=list(last["output_ids"]); n=len(tokens)
    assert 0<n<=cap and meta["prompt_tokens"]==len(ids) and n==meta["completion_tokens"] and meta["num_retractions"]==0
    if arm!="A": assert meta["spec_verify_ct"]>0
    reason=meta["finish_reason"]
    if not ignore:
        assert not any(v in STOPS for v in tokens[:-1])
        if tokens[-1] in STOPS:
            assert reason["type"]=="stop" and reason.get("matched") in STOPS
        else: assert n==cap and reason["type"]=="length"
    return tokens,dict(elapsed_seconds=elapsed,first_seconds=first[0],first_tokens=first[1],engine_meta=meta,
                       sampling_params=params,end="eos" if reason["type"]=="stop" else "length")


def check_physical(folder,arm):
    binding=read(folder/"bound.json"); p=read(folder/"physical.json")
    assert p["gpu"]==binding["gpu"]==GPU and binding["native_dense_bytes"]==0
    assert binding["speculative"]==(arm!="A") and p["basis"]=="I"
    assert (p["window"],p["protected"],p["layout"])==(16,0,"C128") if GDN else (p["width"],p["high_directions"])==(16,0)
    assert len(p["layers"])==(24 if GDN else 18)
    if arm!="A":
        cache=read(folder/"draft-cache.json")
        assert {"decode1","decode2","extend","prefill"}<=cache.keys()
        assert all(x["key_dtype"]==x["value_dtype"]=="torch.bfloat16" and x["page_size"]==1 and
                   x["key_shape"][1:]==([4,256] if GDN else [1,576]) for x in cache.values())
        if GDN: assert read(folder/"mtp-weights.json")["shared_embedding"] and (folder/"presence.json").is_file()


def main():
    from transformers import AutoTokenizer
    from sglang.srt.server_args import ServerArgs
    import torch,sglang
    mode,arm,folder,*pairs=sys.argv[1:]; folder=Path(folder)
    assert arm==os.environ["RIFT_ARM"] and Path(os.environ["STAGE0_SPEC_EVIDENCE"])==folder
    assert sha(PROTOCOL)==PROTO_SHA and os.environ["CUDA_VISIBLE_DEVICES"]==GPU
    assert torch.cuda.device_count()==1 and "GPU-"+str(torch.cuda.get_device_properties(0).uuid).removeprefix("GPU-")==GPU
    install(); protocol=read(PROTOCOL); argv,checkpoint=arguments(arm,mode=="gate")
    parser=argparse.ArgumentParser(); ServerArgs.add_cli_args(parser)
    cfg=ServerArgs.from_cli_args(parser.parse_args(argv))
    save(folder/"manifest.json",dict(start=utc(),arm=arm,model=MODEL,slot=SLOT,gpu=GPU,argv=argv,mode=mode,
         release_sha256=sha(ROOT/"release.json"),source_sha256=sha(CODE/"source-lock.json"),
         sampler=protocol["sampler"],torch=torch.__version__,
         cuda=torch.version.cuda,sglang=sglang.__version__,protocol_sha256=PROTO_SHA,runtime_sha256=sha(RUNTIME)),True)
    tokenizer=AutoTokenizer.from_pretrained(checkpoint,trust_remote_code=not GDN,local_files_only=True)
    engine=sglang.Engine(server_args=cfg)
    try:
        info=engine.get_server_info()
        ctx=int(argv[argv.index("--context-length")+1])
        assert info["context_length"]==ctx and int(info["max_total_num_tokens"])>=ctx,(ctx,info["max_total_num_tokens"])
        save(folder/"capacity.json",dict(context=ctx,allocated=info["max_total_num_tokens"]),True)
        warm=protocol["cases"]["aime26_01"]["ids"]
        generate(engine,warm,12,1,arm,protocol)
        (folder/"warmed").touch()
        generate(engine,warm,12,2,arm,protocol)
        check_physical(folder,arm)
        if mode=="gate":
            if GDN:
                from study import panel
                text=next(x["text"] for x in panel() if x["role"]=="holdout")
                short=tokenizer(text,add_special_tokens=False).input_ids[:96]
            else:
                from prefixes import load
                short=load(STUDY)[1][3,2048]
            (folder/"sample").write_text("short"); (folder/"record").touch()
            try: tokens,timing=generate(engine,short,48,1,arm,protocol,greedy=True)
            finally: (folder/"record").unlink(missing_ok=True)
            save(folder/"gate-short.json",dict(output_ids=tokens,inputs_sha=tokens_sha(short),**timing),True)
            if arm!="A" and (arm==os.environ["DYN_GATE_ARM"]):
                # Start from an actual short AIME prompt. It must really pass
                # the cache threshold while decoding, then pass a second refresh.
                (folder/"sample").write_text("long")
                cap=4368-len(warm)
                tokens,timing=generate(engine,warm,cap,1,arm,protocol,ignore=True)
                assert len(tokens)==cap
                save(folder/"gate-cross.json",dict(question="aime26_01",prompt_count=len(warm),
                     generated=len(tokens),prompt_sha=tokens_sha(warm),token_sha=tokens_sha(tokens),**timing),True)
            return
        assert mode=="formal" and arm!="A"
        for pair in pairs:
            q,s=map(int,pair.split("/")); path=unit(q,s,arm)
            if verified(q,s,arm,close=True): continue
            row=protocol["cases"][f"aime26_{q:02}"]; ids=row["ids"]; assert tokens_sha(ids)==row["prompt_sha"]
            assert row["cap"]==(81920 if GDN else 180224-512-len(ids))
            data=dict(question=row["id"],model=MODEL,method=arm,seed=s,scope="formal",cap=row["cap"],
                      prompt_count=len(ids),prompt_sha256_int64le=row["prompt_sha"],protocol_sha256=PROTO_SHA,
                      study_release=sha(ROOT/"release.json"),source_sha256=sha(CODE/"source-lock.json"),gpu=GPU,worker=str(folder))
            save(path/"start.json",dict(**data,started=utc()))
            (folder/"current-unit").write_text(str(path))
            tokens,timing=generate(engine,ids,row["cap"],s,arm,protocol,path/"progress.json")
            save(path/"result.json",dict(**data,**timing,output_ids=tokens,token_sha256_int64le=tokens_sha(tokens),
                 stop_ids=STOPS,raw_text=tokenizer.decode(tokens,skip_special_tokens=True),
                 raw_text_with_special=tokenizer.decode(tokens,skip_special_tokens=False)),True)
            verified(q,s,arm,close=True)
            (folder/"current-unit").unlink()
    finally: engine.shutdown()

if __name__=="__mp_main__" and "STAGE0_SPEC_EVIDENCE" in os.environ: install()
elif __name__=="__main__": main()
