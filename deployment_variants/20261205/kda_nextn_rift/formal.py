"""Run one complete AIME26 configuration with the frozen 256K protocol."""
from argparse import ArgumentParser
from array import array
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import sys
import time

from study import digest, read, save_json


CODE = Path(__file__).resolve().parent
BASE = Path(os.environ["LING_DEPLOY_ROOT"])
ROOT = Path(os.environ["BCD_RUN"])
EVIDENCE = Path(os.environ["STAGE0_SPEC_EVIDENCE"])
ARM = os.environ["RIFT_ARM"]
GPU = os.environ["CUDA_VISIBLE_DEVICES"]
GATE = os.environ.get("DUAL_GATE") == "1"
PROTOCOL = CODE / "native_256k_protocol.json"
PROTOCOL_SHA = "71100b47ef5035ab7db48e3c29dd2e01d45472340e060182803291314b54d38f"
DRAFT_SHA = "43bda2b471817329b0d701e5e0c67996779b04cee377ac55205922b0cf960de6"
CONTEXT = 262144
METHOD = f"Ling_LeapQuant_W16_R4_NEXTN_{ARM}"


def digest_tokens(values):
    assert sys.byteorder == "little"
    return sha256(array("q",values).tobytes()).hexdigest()


def install():
    from target import install as install_target
    install_target()


def generate(engine, case, sampler, seed, cap, progress=None, check_budget=False):
    eos = sampler["EOS"]
    arguments = dict(temperature=sampler["temperature"],top_k=sampler["top_k"],top_p=sampler["top_p"],
                     repetition_penalty=sampler["repetition_penalty"],sampling_seed=seed,
                     max_new_tokens=cap,ignore_eos=check_budget,no_stop_trim=True)
    if not check_budget:
        arguments["stop_token_ids"] = [eos]
    first = None
    next_report = 1
    last = None
    start = time.monotonic()
    for item in engine.generate(input_ids=case["ids"],sampling_params=arguments,stream=True):
        now = time.monotonic()
        n = int(item["meta_info"]["completion_tokens"])
        if n and first is None:
            first = (n,now)
        if progress is not None and n >= next_report:
            save_json(progress,dict(tokens=n,elapsed_seconds=now-start,gpu=GPU,arm=ARM))
            next_report = (n//512+1)*512
        last = item
    elapsed = time.monotonic()-start
    assert last is not None and first is not None
    meta = last["meta_info"]
    tokens = list(last["output_ids"])
    assert len(tokens)==int(meta["completion_tokens"]) and int(meta["prompt_tokens"])==len(case["ids"])
    assert 0<len(tokens)<=cap and meta["num_retractions"]==0 and meta["spec_verify_ct"]>0
    if check_budget:
        assert len(tokens)==cap and meta["finish_reason"]["type"]=="length"
    elif tokens[-1]==eos:
        assert eos not in tokens[:-1] and meta["finish_reason"]["type"]=="stop"
    else:
        assert eos not in tokens and len(tokens)==cap and meta["finish_reason"]["type"]=="length"
    timing = dict(elapsed_seconds=elapsed,first_chunk_tokens=first[0],first_chunk_seconds=first[1]-start,
                  decode_seconds=max(0.0,elapsed-(first[1]-start)),engine_meta=meta,sampling_params=arguments)
    return tokens,timing


def qualify(engine, protocol):
    warm = protocol["cases"]["aime26_01"]
    generate(engine,warm,protocol["sampler"],1,48,check_budget=True)
    if GATE:
        assert read(EVIDENCE/"prefix-branches.json")["next_outputs_and_all_packed_fields_exact"]
        (EVIDENCE/"sample").write_text("long\n")
    (EVIDENCE/"warmed").touch()
    case = protocol["cases"]["aime26_30"]
    tokens,timing = generate(engine,case,protocol["sampler"],1,4608 if GATE else 64,check_budget=True)
    physical = read(EVIDENCE/"physical.json")
    assert physical["graph"] and physical["recurrent_layers"]==18
    reads = {}
    if GATE:
        for route in ("decode1","decode2","extend"):
            receipts = list(EVIDENCE.glob(f"reads-long-{route}*-budget.json"))
            assert receipts,route
            row = read(receipts[0])
            assert row["history"]>4096 and row["physical_ids_verified"]
            expected = row["history"] if ARM=="B" else 4096
            assert row["visible_history"]==expected
            reads[route] = dict(history=row["history"],visible=expected,physical_ids_verified=True)
        assert (EVIDENCE/"strict-sampling.json").is_file()
        if ARM=="D":
            assert len(list((EVIDENCE/"selection-long").glob("refresh-*.json")))>=2
    save_json(EVIDENCE/"qualified.json",dict(gpu=GPU,arm=ARM,context=CONTEXT,physical=physical,
              verification_rounds=timing["engine_meta"]["spec_verify_ct"],output_tokens=len(tokens),
              full_history_reads=reads,check="PASS"))


def run():
    import sglang
    import torch
    from sglang.srt.server_args import ServerArgs
    from transformers import AutoTokenizer

    assert digest(PROTOCOL)==PROTOCOL_SHA and torch.cuda.device_count()==1
    assert "GPU-"+str(torch.cuda.get_device_properties(0).uuid).removeprefix("GPU-")==GPU
    assert torch.cuda.get_device_capability()==(8,9)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    ready = read(BASE/"ops/models-ready.json")
    assert ready["gpu"]==GPU and ready["draft_sha256"]==DRAFT_SHA
    assert digest(Path(ready["draft"])/"model-mtp.safetensors")==DRAFT_SHA
    protocol = read(PROTOCOL)
    assert protocol["context_length"]==CONTEXT and len(protocol["cases"])==30
    config = read(BASE/"source/gpu2/run/kda_cuda_graph/qualification/runtime.json")
    args = list(config["common_server_args"])
    assert "--enable-deterministic-inference" in args
    for flag in ("--context-length","--max-total-tokens"):
        args[args.index(flag)+1]=str(CONTEXT)
    args[args.index("--mem-fraction-static")+1]="0.82"
    args += ["--model-path",ready["target"],"--host","127.0.0.1","--port","32965",
             "--chunked-prefill-size","-1","--max-prefill-tokens","4096","--stream-interval","64",
             "--speculative-algorithm","NEXTN","--speculative-draft-model-path",ready["draft"],
             "--speculative-num-steps","3","--speculative-eagle-topk","1","--speculative-num-draft-tokens","4",
             "--speculative-accept-threshold-single","1.0","--speculative-accept-threshold-acc","1.0"]
    parser=ArgumentParser()
    ServerArgs.add_cli_args(parser)
    settings=ServerArgs.from_cli_args(parser.parse_args(args))
    tokenizer=AutoTokenizer.from_pretrained(ready["target"],local_files_only=True,trust_remote_code=True)
    cases=[(q,s) for s in (1,2) for q in sorted(protocol["cases"])]
    install()
    save_json(EVIDENCE/"manifest.json",dict(arm=ARM,gpu=GPU,method=METHOD,protocol_sha256=PROTOCOL_SHA,
              source_sha256=digest(CODE/"SHA256SUMS"),draft_sha256=DRAFT_SHA,
              plans=cases,argv=args,gate=GATE,torch=torch.__version__,sglang=sglang.__version__))
    engine=sglang.Engine(server_args=settings)
    try:
        info=engine.get_server_info()
        capacity=(int(info["context_length"]),int(info["max_total_num_tokens"]))
        assert capacity[0]==CONTEXT and capacity[1]>=CONTEXT,capacity
        save_json(EVIDENCE/"capacity.json",dict(context=CONTEXT,allocated=int(info["max_total_num_tokens"])))
        qualify(engine,protocol)
        if GATE:
            print(f"Qualified {ARM}: 262144 KV slots, actual reads, W16 rollback and CUDA Graph",flush=True)
            return
        records={}
        for q,seed in cases:
            case=protocol["cases"][q]
            assert len(case["ids"])+case["cap"]+512==CONTEXT and digest_tokens(case["ids"])==case["prompt_sha"]
            dest=ROOT/"endpoints"/ARM/q/str(seed)
            dest.mkdir(parents=True,exist_ok=True)
            if not (dest/"result.json").is_file():
                print(f"Formal {ARM} {q} seed={seed}",flush=True)
                (EVIDENCE/"current-unit").write_text(str(dest))
                tokens,timing=generate(engine,case,protocol["sampler"],seed,case["cap"],dest/"progress.json")
                end="eos" if tokens[-1]==protocol["sampler"]["EOS"] else "length"
                save_json(dest/"result.json",dict(scope="formal",model="kda",method=METHOD,arm=ARM,
                          gpu=GPU,question=q,seed=seed,cap=case["cap"],protocol_sha256=PROTOCOL_SHA,
                          prompt_sha256_int64le=case["prompt_sha"],source_sha256=digest(CODE/"SHA256SUMS"),
                          end=end,output_ids=tokens,token_sha256_int64le=digest_tokens(tokens),
                          raw_text=tokenizer.decode(tokens,skip_special_tokens=True),**timing))
                (EVIDENCE/"current-unit").unlink()
            subprocess.run([sys.executable,"-B",str(CODE/"score_unit.py"),str(dest)],
                           env=dict(os.environ,CUDA_VISIBLE_DEVICES="",TOKENIZERS_PARALLELISM="false"),check=True)
            records[f"{q}/{seed}"]=digest(dest/"score.json")
            print(f"Scored {ARM} {q} seed={seed}",flush=True)
        save_json(ROOT/"endpoints"/ARM/"complete.json",dict(arm=ARM,method=METHOD,gpu=GPU,scored=60,records=records))
    finally:
        engine.shutdown()


if __name__=="__mp_main__":
    install()
elif __name__=="__main__":
    run()
