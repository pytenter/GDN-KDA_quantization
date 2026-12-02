"""Restart a generation panel by configuration/question/seed. Completed units are immutable."""
import argparse
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import subprocess
import time
import torch
from endpoint_protocol import FIRST_SEEDS,FORMAL,ints_sha
from models import Model
from plans import assets,boundary,methods
from study import ROOT,ARCH,digest,read,save_json


def definition(kind):
    base=ROOT/"run"/kind
    protocol=read(base/"endpoint_protocol.json")
    assert protocol["frozen_masks"]==digest(base/"fit/masks_frozen.json")
    assert (base/"qualification/real_model.json").is_file()
    # Endpoint comparisons follow completion of independent joint validation.
    assert (base/"replay/complete.json").is_file()
    assert (base/"fixed/complete.json").is_file()
    return protocol


def define_jobs(kind,protocol,mode,labels,questions,seeds):
    cases=protocol["cases"]; labels=labels or FORMAL[kind];seeds=seeds or FIRST_SEEDS[kind]
    assert set(labels)<=set(methods(kind)) and len(set(seeds))==len(seeds)
    keys=list(cases) if not questions else [f"aime26_{i:02d}" for i in questions]
    assert set(keys)<=set(cases)
    if mode=="smoke":keys=keys[:1];seeds=seeds[:1]
    for seed in seeds:
        for key in keys:
            for label in labels:
                yield cases[key],label,seed


@contextlib.contextmanager
def locked_unit(path):
    path.mkdir(parents=True,exist_ok=True)
    with (path/"worker.lock").open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield


def generate_verified(kind,mode,jobs,model_id,producer,output_base=None):
    base=output_base if output_base is not None else ROOT/"run"/kind
    identity=digest(ROOT/"run"/kind/"endpoint_protocol.json")
    assert digest(base/"endpoint_protocol.json")==identity
    for row,label,seed in jobs:
        unit=base/"endpoints"/mode/row["id"]/str(seed)/label
        with locked_unit(unit):
            file=unit/"result.json";valid=unit/"validated.json"
            if valid.exists():
                previous=read(valid)
                assert previous["sha256"]==digest(file) and previous["protocol_sha256"]==identity
                if output_base is not None:
                    assert read(file)["runtime"]["backend_id"]==model_id["backend_id"]
                continue
            if file.exists():
                # An interruption between atomic publication and validation can be resumed.
                result=read(file)
            else:
                info=dict(model=kind,method=label,question=row["id"],seed=seed,scope=mode,
                    cap=min(12,row["cap"]) if mode=="smoke" else row["cap"],protocol_sha256=identity,
                    prompt_sha256_int64le=row["prompt_sha"],prompt_count=len(row["ids"]),runtime=model_id)
                save_json(unit/"start.json",dict(**info,start_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())))
                result=dict(**info,**producer(row,label,seed,info["cap"],unit))
                save_json(file,result)
            assert [result[x] for x in ("model","method","question","seed","scope","protocol_sha256")]==[kind,label,row["id"],seed,mode,identity]
            if output_base is not None:
                assert result["runtime"]["backend_id"]==model_id["backend_id"]
            ids=result["output_ids"]
            assert 0<len(ids)<=result["cap"] and result["token_sha256_int64le"]==ints_sha(ids)
            assert result["end"]==("eos" if ids[-1] in result["stop_ids"] else "length")
            assert result["end"]=="eos" or len(ids)==result["cap"]
            assert result["prompt_sha256_int64le"]==ints_sha(row["ids"]) and result["writes_per_layer"]==len(ids)
            if mode=="formal":assert result["cap"]==row["cap"]
            save_json(valid,dict(sha256=digest(file),protocol_sha256=identity,model=kind,method=label,sample=row["id"],
                seed=seed,scope=mode,token_count=len(ids),finish=result["end"]))
            print("closed generation",kind,mode,row["id"],seed,label,len(ids),result["end"],flush=True)
            if mode=="formal":
                env=dict(os.environ,CUDA_VISIBLE_DEVICES="")
                subprocess.run(["bash",str(ROOT/"run.sh"),kind,"score","--record",str(valid)],
                    check=True,env=env)


def qwen(kind,mode,jobs):
    assert torch.cuda.device_count()==1
    uuid=str(torch.cuda.get_device_properties(0).uuid).removeprefix("GPU-")
    assert uuid=="ea000001-0000-4000-8000-000000000001",(uuid,os.environ.get("CUDA_VISIBLE_DEVICES"))
    model=Model(kind);bank=assets(kind)
    from official_sampler import build_warpers,stop_ids,sample_next,setup_seed
    def produce(row,label,seed,cap,unit):
        setup_seed(seed);rng=torch.Generator(device="cuda").manual_seed(seed)
        processor=build_warpers();stops=stop_ids(model.tokenizer)
        tokens=[];started=time.monotonic()
        with torch.inference_mode(),boundary(model,methods(kind)[label],bank) as b:
            cache=b.new_cache()
            logits,cache=model.forward(row["ids"],cache,0)
            seen=torch.zeros_like(logits,dtype=torch.bool);p=len(row["ids"])
            while True:
                if not torch.isfinite(logits).all():raise FloatingPointError((label,row["id"],len(tokens)))
                token,_=sample_next(processor,logits,seen,rng);seen.scatter_(1,token,True)
                i=int(token.item());tokens.append(i)
                if len(tokens)%256==0:
                    save_json(unit/"progress.json",dict(tokens=len(tokens),elapsed=time.monotonic()-started))
                if i in stops or len(tokens)==cap:break
                logits,cache=model.forward([i],cache,p+len(tokens)-1)
            b.check(cache,len(tokens))
            assert cache.get_seq_length()==p+len(tokens)-1
            mem=next(iter(b.values.values()))
            actual=mem.memory() if hasattr(mem,"memory") else dict(dense_fp32=mem.untyped_storage().nbytes())
        return dict(output_ids=tokens,token_sha256_int64le=ints_sha(tokens),stop_ids=sorted(stops),
            end="eos" if tokens[-1] in stops else "length",raw_text=model.tokenizer.decode(tokens,skip_special_tokens=True),
            raw_text_with_special=model.tokenizer.decode(tokens,skip_special_tokens=False),
            writes_per_layer=len(tokens),next_reads_per_layer=len(tokens)-1,actual_state_tensors_one_layer=actual,
            elapsed_seconds=time.monotonic()-started,prefill_write_policy="one native chunk end write, then one per decode")
    generate_verified(kind,mode,jobs,model.identity,produce)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("kind",choices=("gdn","kda"));p.add_argument("--mode",choices=("smoke","formal"),required=True)
    p.add_argument("--methods",nargs="+");p.add_argument("--questions",nargs="+",type=int);p.add_argument("--seeds",nargs="+",type=int)
    args=p.parse_args()
    spec=definition(args.kind)
    tasks=list(define_jobs(args.kind,spec,args.mode,args.methods,args.questions,args.seeds))
    if args.mode=="formal" and not args.questions:
        # Validate the completed pilot's parsing before enlarging the panel.
        subprocess.run(["bash",str(ROOT/"run.sh"),args.kind,"score"],env=dict(os.environ,CUDA_VISIBLE_DEVICES=""),check=True)
    if args.kind=="gdn":qwen(args.kind,args.mode,tasks)
    else:
        from ling_bench import ling
        ling(args.mode,tasks)

    if args.mode=="formal" and not args.questions and not args.methods:
        os.execl("/bin/bash","bash",str(ROOT/"close_panel.sh"),args.kind)
