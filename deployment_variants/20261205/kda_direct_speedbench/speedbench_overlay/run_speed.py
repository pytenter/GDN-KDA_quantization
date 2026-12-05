"""One SGLang Engine entry point for all draft history policies."""
from argparse import ArgumentParser
from array import array
from hashlib import sha256
from pathlib import Path
import json
import os
import subprocess
import time

ARM=os.environ.get("SPEED_ARM")
PHASE=os.environ.get("SPEED_PHASE")
CAP=1024
EOS=156895

def load(path):
    return json.loads(path.read_text())

def dump(path,data):
    temp=path.with_suffix(".partial")
    temp.write_text(json.dumps(data,indent=2)+"\n")
    temp.replace(path)

def install():
    from long_prefill import install as install_long
    from target import install as install_target
    import timing_hooks
    install_long(PHASE in ("qual","diagnostic"))
    timing_hooks.install(ARM,PHASE)
    install_target()
    from policies import bind
    bind()

def generate(engine,ids,cap=CAP):
    t0=time.perf_counter()
    first=None
    last=None
    for item in engine.generate(input_ids=ids,stream=True,sampling_params={
            "temperature":0,"top_k":1,"top_p":1.0,"max_new_tokens":cap,
            "stop_token_ids":[EOS],"ignore_eos":False,"no_stop_trim":True,"sampling_seed":1}):
        now=time.perf_counter()
        if first is None and item["meta_info"]["completion_tokens"]:
            first=(now,item["meta_info"]["completion_tokens"])
        last=item
    end=time.perf_counter()
    assert first is not None and last is not None
    tokens=last["output_ids"]
    meta=last["meta_info"]
    assert meta["prompt_tokens"]==len(ids) and len(tokens)==meta["completion_tokens"]
    assert meta.get("cached_tokens",0)==0 and meta.get("num_retractions",0)==0
    assert 0<len(tokens)<=cap
    finish=meta["finish_reason"]
    assert finish["type"]=="stop" or (finish["type"]=="length" and len(tokens)==cap),finish
    return tokens,meta,first[0]-t0,first[1],end-t0

def main():
    import sglang
    import torch
    from transformers import AutoTokenizer
    from sglang.srt.server_args import ServerArgs
    cli=ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("reference",type=Path)
    cli.add_argument("jobs",choices=("qualification","initial","reserve","relit","calibrating"))
    cli.add_argument("--subset",default=None)
    a=cli.parse_args()
    evidence=Path(os.environ["STAGE0_SPEC_EVIDENCE"])
    manifest=load(a.root/"dataset.json")
    reference=load(a.reference)
    assert sglang.__version__==reference["sglang"] and torch.__version__==reference["torch"]
    assert torch.cuda.device_count()==1 and torch.cuda.get_device_capability()==(8,9)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    argv=list(reference["argv"])
    for key,value in {"--max-prefill-tokens":"8192","--chunked-prefill-size":"8192",
                      "--stream-interval":"1","--port":"32975"}.items():
        argv[argv.index(key)+1]=value
    if PHASE=="formal":
        argv.extend(["--decode-log-interval","10000000","--log-level","warning"])
    model=Path(argv[argv.index("--model-path")+1])
    draft=Path(argv[argv.index("--speculative-draft-model-path")+1])
    assert sha256((draft/"model-mtp.safetensors").read_bytes()).hexdigest()==reference["draft_sha256"]
    tokenizer=AutoTokenizer.from_pretrained(model,local_files_only=True,trust_remote_code=True)
    rows={row["question_id"]:row for row in map(json.loads,(a.root/"prompts.jsonl").read_text().splitlines())}
    if a.jobs=="calibrating":
        manifest["calibrating"]=["ruler-000","ruler-002"]
    ids_to_run=manifest[a.jobs]
    if a.subset is not None:
        ids_to_run=ids_to_run[int(a.subset)::2]
    if not ids_to_run:
        raise ValueError("Empty benchmark subset")
    parser=ArgumentParser()
    ServerArgs.add_cli_args(parser)
    server=ServerArgs.from_cli_args(parser.parse_args(argv))
    env=dict(arm=ARM,phase=PHASE,jobs=a.jobs,argv=argv,gpu=torch.cuda.get_device_name(),
       gpu_uuid=os.environ["CUDA_VISIBLE_DEVICES"],source_sha256=reference["source_sha256"],
       draft_sha256=reference["draft_sha256"],sglang=sglang.__version__,torch=torch.__version__,
       git_base="4912bda93304f1e484e53753c2d6722a31446f05",model_tokenizer_sha256={
           fn:sha256((model/fn).read_bytes()).hexdigest() for fn in ("config.json","tokenizer.json","tokenizer_config.json")},
       driver=subprocess.check_output(["nvidia-smi","--query-gpu=driver_version","--format=csv,noheader"],text=True).strip(),
       code_sha256={path.name:sha256(path.read_bytes()).hexdigest() for path in sorted((a.root/"source").glob("*.py"))},
       target_checkpoint_fingerprint="see deployment models-ready fingerprint",
       dataset=manifest, prompt_format="Ling chat template, enable_thinking=False, no truncation",
       sampling=dict(temperature=0,top_k=1,top_p=1.0,max_new_tokens=CAP,ignore_eos=False,eos=EOS,seed=1),
       sample_ids=ids_to_run)
    dump(evidence/"manifest.json",env)
    counter=None
    if PHASE=="formal":
        from counters import Counter
        counter=Counter(evidence,client=True)
    install()
    engine=sglang.Engine(server_args=server)
    pointer=evidence/"current-unit"
    try:
        warm=tokenizer.apply_chat_template([dict(role="user",content="Reply directly with a short list of even numbers.")],
                add_generation_prompt=True,enable_thinking=False,tokenize=False)
        warm=tokenizer(warm,add_special_tokens=False).input_ids
        tokens,_,_,_,_=generate(engine,warm,32)
        dump(evidence/"short-tokens.json",tokens)
        (evidence/"warmed").touch()
        if PHASE in ("formal","diagnostic"):
            prompt=tokenizer.apply_chat_template([dict(role="user",content=rows[manifest["warm_prompt"]]["turns"][0])],
                      add_generation_prompt=True,enable_thinking=False,tokenize=False)
            warm_ids=tokenizer(prompt,add_special_tokens=False).input_ids
            warm_unit=evidence/"priming"
            warm_unit.mkdir()
            (warm_unit/"prompt-length.txt").write_text(str(len(warm_ids))+"\n")
            pointer.write_text(str(warm_unit))
            warm_tokens,_,_,_,_=generate(engine,warm_ids,256)
            pointer.unlink()
            dump(warm_unit/"settings.json",dict(id=manifest["warm_prompt"],prompt_tokens=len(warm_ids),
                 completion_tokens=len(warm_tokens),out_of_measurement=True))
        for case in ids_to_run:
            if a.jobs=="calibrating":
                root=Path(os.environ["SPEED_RUN_ROOT"]).parents[1]/"ruler-v1-cd-128k-20261205"/"data"
                archived=array("I",(root/f"{case}.u32").read_bytes())
                ids=list(archived[:16384])
            else:
                row=rows[case]
                prompt=tokenizer.apply_chat_template([dict(role="user",content=row["turns"][0])],
                      add_generation_prompt=True,enable_thinking=False,tokenize=False)
                ids=tokenizer(prompt,add_special_tokens=False).input_ids
                assert 24576<len(ids)<65536, (case,len(ids))
            input_sha=sha256(array("I",ids).tobytes()).hexdigest()
            out=evidence/case
            out.mkdir()
            (out/"prompt-length.txt").write_text(str(len(ids))+"\n")
            pointer.write_text(str(out))
            (evidence/"sample").write_text(case)
            print(f"START {ARM} {case} {len(ids)} input tokens",flush=True)
            tokens,meta,ttft,first_tokens,elapsed=generate(engine,ids,32 if a.jobs=="calibrating" else CAP)
            rounds=meta["spec_verify_ct"]
            accepted=meta["spec_accepted_drafts"]
            assert rounds>0 and meta["spec_proposed_drafts"]==rounds*3
            physical=load(evidence/"physical.json")
            assert physical["graph"] and physical["window"]==16 and physical["leapquant_rank"]==4
            dump(out/"result.json",dict(id=case,arm=ARM,input_sha256_uint32le=input_sha,
                prompt_tokens=len(ids),output_ids=tokens,completion_tokens=len(tokens),
                finish=meta["finish_reason"],ttft_seconds=ttft,end_to_end_seconds=elapsed,
                decode_seconds=elapsed-ttft,first_chunk_tokens=first_tokens,
                decode_tok_s=(len(tokens)-first_tokens)/(elapsed-ttft),rounds=rounds,
                accepted_tokens=accepted,accepted_per_round=accepted/rounds,
                commit_per_round=meta["spec_accept_length"], proposed_tokens=meta["spec_proposed_drafts"],
                physical=physical,cached_prompt_tokens=meta.get("cached_tokens",0)))
            if counter is not None:
                dump(out/"refresh.json",counter.snapshot(out))
            pointer.unlink()
            print(f"DONE {ARM} {case} {len(tokens)} output tokens",flush=True)
        if counter is None:
            generate(engine,warm,16)
        for case in ids_to_run:
            assert (evidence/case/"refresh.json").is_file(),case
    finally:
        engine.shutdown()

if __name__=="__mp_main__":
    install()
elif __name__=="__main__":
    main()

