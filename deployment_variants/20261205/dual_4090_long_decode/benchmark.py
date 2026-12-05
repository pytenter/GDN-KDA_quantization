from argparse import ArgumentParser
from array import array
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import time


ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
MODEL = os.environ["DUAL_MODEL"]
ARM = os.environ["DUAL_ARM"]
OUT = Path(os.environ["STAGE0_SPEC_EVIDENCE"])
GPU = os.environ["CUDA_VISIBLE_DEVICES"]
SEED = 1
QUESTION = "aime26_30"
CAPACITY = 82432
HORIZONS = (10240, 40960, 81920)
WINDOW = 2048
BASE = Path("/srv/recurrent-assets")
TARGET = BASE/("zypan_ling_dist/models/Qwen3.5-9B" if MODEL=="gdn" else "models/Ling-3.0-tiny")
sys.path[:0] = [str(ROOT),str(ROOT/MODEL),str(PROJECT)]


def write(file, obj):
    pending=file.with_suffix(".pending")
    pending.write_text(json.dumps(obj,allow_nan=False,sort_keys=True)+"\n")
    pending.replace(file)


def digest(file):
    with file.open("rb") as fd:
        return __import__("hashlib").file_digest(fd,"sha256").hexdigest()


def inputs():
    path = PROJECT/"run/gdn/endpoint_protocol.json" if MODEL=="gdn" else ROOT/"kda_protocol.json"
    expect = "5c3ba4abedf8f060f65b4c2b5627db6aa1f4268761645833c609b5059f16c152" if MODEL=="gdn" else "71100b47ef5035ab7db48e3c29dd2e01d45472340e060182803291314b54d38f"
    assert digest(path)==expect
    protocol=json.loads(path.read_bytes())
    case=protocol["cases"][QUESTION]
    assert sha256(array("q",case["ids"]).tobytes()).hexdigest()==case["prompt_sha"]
    assert len(case["ids"])+81920 <= CAPACITY
    return protocol, case, expect


def install_seed():
    import torch
    from sglang.srt.runtime_context import get_exec
    from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo

    original=SamplingBatchInfo.from_schedule_batch.__func__

    def explicit_seed(cls,batch,vocab_size):
        result=original(cls,batch,vocab_size)
        assert not get_exec().deterministic.enable_deterministic_inference
        seeds=[req.sampling_params.sampling_seed for req in batch.reqs]
        if seeds and all(isinstance(s,int) for s in seeds):
            assert result.sampling_seed is None
            result.sampling_seed=torch.tensor(seeds,dtype=torch.int64,device=batch.device)
            receipt=OUT/"request_seed.json"
            if not receipt.exists():
                write(receipt,dict(explicit_seed=seeds,deterministic_inference=False))
        return result

    SamplingBatchInfo.from_schedule_batch=classmethod(explicit_seed)


def install():
    install_seed()
    if ARM!="fp":
        from target import install as install_target
        install_target(MODEL,ARM)


def flags():
    if MODEL=="gdn":
        argv=json.loads((PROJECT/"run/gdn_cuda_graph/qualification/runtime.json").read_bytes())["args"]
    else:
        argv=json.loads((ROOT/"kda_flags.json").read_bytes())
    argv=list(argv)
    assert argv.count("--enable-deterministic-inference")<=1
    if "--enable-deterministic-inference" in argv:
        argv.remove("--enable-deterministic-inference")
    for flag,value in (("--context-length",str(CAPACITY)),("--max-total-tokens",str(CAPACITY)),
                       ("--model-path",str(TARGET)),("--port","32950" if MODEL=="gdn" else "32951")):
        argv[argv.index(flag)+1]=value
    argv+=["--chunked-prefill-size","-1","--max-prefill-tokens","4096","--stream-interval","64",
           "--random-seed",str(SEED)]
    if ARM in ("full","rift"):
        draft=TARGET if MODEL=="gdn" else ROOT/"ling-draft"
        if MODEL=="kda":
            assert digest(draft/"model-mtp.safetensors")=="43bda2b471817329b0d701e5e0c67996779b04cee377ac55205922b0cf960de6"
        argv+=["--speculative-algorithm","NEXTN","--speculative-draft-model-path",str(draft),
               "--speculative-num-steps","3","--speculative-eagle-topk","1","--speculative-num-draft-tokens","4",
               "--speculative-accept-threshold-single","1.0","--speculative-accept-threshold-acc","1.0"]
    return argv


def measured_window(events, target):
    high = events[-1]
    assert high["tokens"] >= target and len(events) >= 2
    threshold = target - WINDOW
    # Speculative rounds can cross the nominal start and end in one
    # streaming update. In that case use the last observed lower endpoint.
    low = next((event for event in events[:-1] if event["tokens"] >= threshold), events[-2])
    count = high["tokens"] - low["tokens"]
    duration = high["seconds"] - low["seconds"]
    assert count > 0 and duration > 0
    result = dict(start=low, end=high, tokens=count, seconds=duration, tps=count/duration)
    if low["tokens"] < threshold:
        result["window_left_expanded"] = True
    return result


def generate(engine,ids,sampler,stops,cap,timed):
    params=dict(sampling_seed=SEED,max_new_tokens=cap,temperature=sampler["temperature"],
                top_k=sampler["top_k"],top_p=sampler["top_p"],presence_penalty=sampler.get("presence_penalty",0.0),
                repetition_penalty=sampler.get("repetition_penalty",1.0),ignore_eos=True,no_stop_trim=True)
    start=time.monotonic()
    events=[]
    windows={}
    first_eos=None
    stops=set(stops)
    for item in engine.generate(input_ids=ids,sampling_params=params,stream=True):
        now=time.monotonic()-start
        meta=item["meta_info"]
        n=int(meta["completion_tokens"])
        if n and (not events or n>events[-1]["tokens"]):
            last=events[-1]["tokens"] if events else 0
            events.append(dict(tokens=n,seconds=now,verify_rounds=meta.get("spec_verify_ct")))
            if first_eos is None:
                first_eos=next((last+i for i,v in enumerate(item["output_ids"][last:],1) if v in stops),None)
            if timed:
                for target in HORIZONS:
                    if n<target or str(target) in windows:
                        continue
                    windows[str(target)]=measured_window(events, target)
                if n//512>last//512 or last==0:
                    write(OUT/"progress.json",dict(tokens=n,seconds=now,first_eos=first_eos,
                                                   rounds=meta.get("spec_verify_ct"),windows=windows))
    output=list(item["output_ids"])
    assert events[-1]["tokens"]==len(output)==cap and meta["num_retractions"]==0 and meta["prompt_tokens"]==len(ids)
    assert (int(meta.get("spec_verify_ct") or 0)>0)==(ARM in ("full","rift"))
    expected=[i for i,x in enumerate(output,1) if x in stops]
    assert first_eos==(expected[0] if expected else None)
    assert not timed or set(windows)=={str(target) for target in HORIZONS if target<=len(output)}
    return dict(count=len(output),first_eos=first_eos,events=events,windows=windows,tokens=output,meta=meta,sampling=params)


def main():
    import torch,sglang
    from sglang.srt.server_args import ServerArgs
    from transformers import AutoTokenizer
    assert torch.cuda.device_count()==1
    assert "GPU-"+str(torch.cuda.get_device_properties(0).uuid).removeprefix("GPU-")==GPU
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    protocol,case,ph=inputs()
    cap=int(os.environ.get("DUAL_CAP","81920"))
    argv=flags()
    out=OUT
    tok=AutoTokenizer.from_pretrained(TARGET,local_files_only=True,trust_remote_code=MODEL=="kda")
    if MODEL=="gdn":
        from gdn_speed_fixture import official
        stops=sorted(official().stop_ids(tok))
    else:
        stops=[protocol["sampler"]["EOS"]]
    parser=ArgumentParser()
    ServerArgs.add_cli_args(parser)
    cfg=ServerArgs.from_cli_args(parser.parse_args(argv))
    install()
    write(out/"manifest.json",dict(model=MODEL,arm=ARM,argv=argv,gpu=GPU,cap=cap,question=QUESTION,seed=SEED,
                                   protocol_sha256=ph,prompt_sha256=case["prompt_sha"],stops=stops,
                                   torch=torch.__version__,sglang=sglang.__version__,cuda=torch.version.cuda))
    engine=sglang.Engine(server_args=cfg)
    try:
        info=engine.get_server_info()
        assert info["context_length"]==CAPACITY and info["max_total_num_tokens"]>=CAPACITY
        write(out/"engine.json",{k:info.get(k) for k in ("context_length","max_total_num_tokens","cuda_graph_config",
              "attention_backend","enable_deterministic_inference","speculative_algorithm")})
        warm=generate(engine,protocol["cases"]["aime26_01"]["ids"],protocol["sampler"],stops,48,False)
        assert (out/"request_seed.json").is_file()
        if ARM!="fp":
            assert (out/"physical.json").is_file()
        if ARM!="fp":
            assert json.loads((out/"physical.json").read_bytes())["graph"], "target did not replay CUDA Graph"
        if ARM in ("full","rift") and os.environ.get("DUAL_NATIVE_REFERENCE")!="1":
            route=json.loads((out/"target-attention.json").read_bytes())
            assert route["path"]=="four causal split-KV decode rows" and route["cuda_graph"] and not route["deterministic"]
        if os.environ.get("DUAL_GATE")=="1" and ARM in ("full","rift"):
            assert (out/"prefix-branches.json").is_file(), "missed real W16 rollback gate"
        write(out/"warm.json",dict(tokens=warm["count"],meta=warm["meta"]))
        (out/"warmed").touch()
        result=generate(engine,case["ids"],protocol["sampler"],stops,cap,True)
        if os.environ.get("DUAL_GATE")=="1" and ARM=="rift":
            for part in ("decode1","decode2","extend"):
                assert (out/f"read-{part}-long.json").is_file(), f"missing physical RIFT reads: {part}"
            assert len(list((out/"selection-warm").glob("refresh-*.json")))>=2
        write(out/"result.json",result)
        print("COMPLETED",MODEL,ARM,result["count"],result["windows"],flush=True)
    finally:
        engine.shutdown()
    write(out/"complete.json",dict(model=MODEL,arm=ARM,gpu=GPU))


if __name__=="__mp_main__":
    install()
elif __name__=="__main__":
    main()
