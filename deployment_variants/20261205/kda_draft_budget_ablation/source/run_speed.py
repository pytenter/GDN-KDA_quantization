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
    from budget import BUDGET, RECENT, REMOTE
    cli=ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("reference",type=Path)
    cli.add_argument("jobs_file",type=Path)
    a=cli.parse_args()
    evidence=Path(os.environ["STAGE0_SPEC_EVIDENCE"])
    dataset=load(a.root/"dataset.json")
    frozen=load(a.root/"input_manifest.json")
    reference=load(a.reference)
    request_ids=load(a.jobs_file)
    assert request_ids and all(case in dataset["initial"] for case in request_ids)
    assert os.sys.byteorder=="little" and array("I").itemsize==4
    assert sglang.__version__==reference["sglang"] and torch.__version__==reference["torch"]
    assert torch.cuda.device_count()==1 and torch.cuda.get_device_capability()==(8,9)
    assert torch.cuda.get_device_name()=="NVIDIA GeForce RTX 4090"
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
    parser=ArgumentParser()
    ServerArgs.add_cli_args(parser)
    server=ServerArgs.from_cli_args(parser.parse_args(argv))
    assert server.tp_size==1 and server.max_running_requests==1 and server.context_length==262144
    assert server.speculative_algorithm=="NEXTN" and server.speculative_num_steps==3
    assert server.speculative_eagle_topk==1 and server.speculative_num_draft_tokens==4
    assert server.speculative_accept_threshold_single==server.speculative_accept_threshold_acc==1.0
    assert server.disable_radix_cache and not server.disable_cuda_graph and server.enable_deterministic_inference
    from target import LeapLayer
    from leap_codec import Checkpoint
    from inspect import getfile
    target_path=Path(getfile(LeapLayer))
    codec_path=Path(getfile(Checkpoint))
    assert target_path.parent==codec_path.parent and codec_path.parent.name==reference["source_sha256"]
    assert sha256(codec_path.read_bytes()).hexdigest()=="e4929f8ece9eaafb39ba3e4953af3b235015aeaf028a1c382438847720af4fed"
    names={"C":"仅保留最近历史","D":"原始 RIFT 动态刷新","F":"目标引导的草稿 KV 刷新"}
    config_id=f"{names[ARM]} · {BUDGET:,} 位置"
    env=dict(policy=names[ARM],config=config_id,phase=PHASE,budget=BUDGET,
       recent=BUDGET if ARM=="C" else RECENT,remote=0 if ARM=="C" else REMOTE,argv=argv,
       target_codec_sha256=sha256(codec_path.read_bytes()).hexdigest(),
       target_hook_sha256=sha256(target_path.read_bytes()).hexdigest(),
       model_index_sha256=sha256((model/"model.safetensors.index.json").read_bytes()).hexdigest(),
       gpu=torch.cuda.get_device_name(),gpu_uuid=os.environ["CUDA_VISIBLE_DEVICES"],
       source_sha256=reference["source_sha256"],draft_sha256=reference["draft_sha256"],
       sglang=sglang.__version__,torch=torch.__version__,cuda=torch.version.cuda,
       driver=subprocess.check_output(["nvidia-smi","--query-gpu=driver_version","--format=csv,noheader"],text=True).strip(),
       code_sha256={path.name:sha256(path.read_bytes()).hexdigest() for path in sorted((a.root/"source").glob("*.py"))},
       prompt_format="Ling chat template; enable_thinking=False; no truncation",
       sampling=dict(temperature=0,top_k=1,top_p=1.0,max_new_tokens=CAP,ignore_eos=False,eos=EOS,seed=1),
       draft_prefill="original SPEED-Bench chunked prefill, no KV-only", sample_ids=request_ids)
    dump(evidence/"manifest.json",env)
    counter=None
    if PHASE=="formal":
        from counters import Counter
        counter=Counter(evidence,client=True)
    tok=AutoTokenizer.from_pretrained(model,local_files_only=True,trust_remote_code=True)
    identity=dict(type="CUDA Graph",physical_state="original LeapQuant rank-4 INT8 W16")
    def input_ids(case):
        raw=(a.root/"tokens"/f"{case}.u32").read_bytes()
        receipt=frozen[case]
        assert len(raw)==receipt["prompt_tokens"]*4 and sha256(raw).hexdigest()==receipt["input_sha256_uint32le"]
        return list(array("I",raw))
    install()
    engine=sglang.Engine(server_args=server)
    pointer=evidence/"current-unit"
    failures=[]
    try:
        info=engine.get_server_info()
        assert info["context_length"]==262144 and info["max_total_num_tokens"]>=262144
        warm=tok.apply_chat_template([dict(role="user",content="Reply directly with a short list of even numbers.")],
                add_generation_prompt=True,enable_thinking=False,tokenize=False)
        warm=tok(warm,add_special_tokens=False).input_ids
        tokens,_,_,_,_=generate(engine,warm,32)
        dump(evidence/"short-tokens.json",tokens)
        (evidence/"warmed").touch()
        # Identical standalone full-length prompt and cap for every engine.
        warm_ids=input_ids(dataset["warm_prompt"])
        warm_unit=evidence/"priming"
        warm_unit.mkdir()
        (warm_unit/"prompt-length.txt").write_text(str(len(warm_ids))+"\n")
        pointer.write_text(str(warm_unit))
        warm_tokens,_,_,_,_=generate(engine,warm_ids,256)
        pointer.unlink()
        dump(warm_unit/"settings.json",dict(id=dataset["warm_prompt"],prompt_tokens=len(warm_ids),
                  completion_tokens=len(warm_tokens),out_of_measurement=True))
        for case in request_ids:
            ids=input_ids(case)
            out=evidence/case
            out.mkdir()
            (out/"prompt-length.txt").write_text(str(len(ids))+"\n")
            pointer.write_text(str(out))
            (evidence/"sample").write_text(case)
            print(f"START {config_id} {case}",flush=True)
            try:
                cap=384 if PHASE=="qual" else CAP
                tokens,meta,ttft,first,elapsed=generate(engine,ids,cap)
                rounds=meta["spec_verify_ct"]
                proposed=meta["spec_proposed_drafts"]
                accepted=meta["spec_accepted_drafts"]
                assert rounds>0 and proposed==rounds*3 and 0<=accepted<=proposed
                physical=load(evidence/"physical.json")
                assert physical["graph"] and physical["window"]==16 and physical["leapquant_rank"]==4
                assert physical["basis"]=="native" and not physical["native_dense"]
                assert physical["target_split_kv_layers"]==[3,7,11,15,19,23]
                assert load(evidence/"bound.json")["native_dense_bytes"]==0
                if counter is not None:
                    counts=counter.snapshot(out)
                    if ARM=="C":
                        assert counts["initial"]==counts["decode"]==0
                    else:
                        assert counts["initial"]==1
                    dump(out/"refresh.json",counts)
                row=dict(**frozen[case],id=case,config=config_id,budget=BUDGET,policy=names[ARM],
                    output_ids=tokens,output_sha256_uint32le=sha256(array("I",tokens).tobytes()).hexdigest(),
                    completion_tokens=len(tokens),max_new_tokens=cap,finish=meta["finish_reason"],
                    ttft_seconds=ttft,end_to_end_seconds=elapsed,decode_seconds=elapsed-ttft,first_chunk_tokens=first,
                    decode_tok_s=(len(tokens)-first)/(elapsed-ttft),rounds=rounds,accepted_tokens=accepted,
                    accepted_per_round=accepted/rounds,commit_per_round=meta["spec_accept_length"],
                    proposed_tokens=proposed,physical=physical,cached_prompt_tokens=meta.get("cached_tokens",0))
                dump(out/"result.json",row)
                print(f"DONE {config_id} {case} {len(tokens)} output tokens",flush=True)
            except Exception as exc:
                dump(out/"failure.json",dict(id=case,config=config_id,error=repr(exc)))
                failures.append(case)
                raise
            finally:
                pointer.unlink(missing_ok=True)
        if counter is None:
            generate(engine,warm,16)  # Flush the last request's independent diagnostics.
        assert all((evidence/case/"refresh.json").is_file() for case in request_ids)
        dump(evidence/"complete.json",dict(config=config_id,requests=request_ids,failures=failures,identity=identity))
    finally:
        engine.shutdown()

if __name__=="__mp_main__":
    install()
elif __name__=="__main__":
    main()
