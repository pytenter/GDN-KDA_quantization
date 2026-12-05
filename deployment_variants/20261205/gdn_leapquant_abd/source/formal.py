"""EOS-terminated Canonical60 with the dual-4090 qualified LeapQuant backend."""
import argparse
from array import array
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
FROZEN = Path(os.environ["GDN_LQ_FROZEN"])
sys.path.insert(0, str(FROZEN))
import benchmark as backend
from study import digest, read, save_json

PROTOCOL_SHA = "5c3ba4abedf8f060f65b4c2b5627db6aa1f4268761645833c609b5059f16c152"
SCORER_SHA = "fa5dd904c7d1887df4b8c23613f37b8d438ea494cb72607b89be8e07d55a343b"
GOLD_SHA = "0a744825990f027c6c4455b78776512964bfdbde1e39e8826ad188c6a0d74b9d"
ARMS = {"leap": "A", "full": "B", "rift": "D"}
ARM = ARMS[backend.ARM]
OUT = backend.OUT


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())


def token_sha(ids):
    values = array("q",ids)
    if sys.byteorder != "little":
        values.byteswap()
    return sha256(values.tobytes()).hexdigest()


def install():
    backend.install()
    from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo

    original = SamplingBatchInfo.from_schedule_batch.__func__
    observed = set()

    def record_seeds(cls, batch, vocab_size):
        result = original(cls, batch, vocab_size)
        seeds = tuple(req.sampling_params.sampling_seed for req in batch.reqs)
        if seeds and all(isinstance(s,int) for s in seeds):
            assert result.sampling_seed is not None
            for seed in seeds:
                if seed not in observed:
                    save_json(OUT/f"request-seed-{seed}.json",
                              dict(seed=seed,explicit_seed_tensor=True,deterministic_inference=False))
                    observed.add(seed)
        return result

    SamplingBatchInfo.from_schedule_batch = classmethod(record_seeds)


def generate(engine,case,seed,stops,sampler,progress=None,cap=81920,hold_eos=False):
    options = dict(max_new_tokens=cap,sampling_seed=seed,temperature=sampler["temperature"],
                   top_k=sampler["top_k"],top_p=sampler["top_p"],presence_penalty=sampler["presence_penalty"],
                   repetition_penalty=sampler.get("repetition_penalty",1.0),stop_token_ids=stops,
                   ignore_eos=hold_eos,no_stop_trim=True)
    start=time.monotonic()
    first=None
    last=None
    next_update=1
    for update in engine.generate(input_ids=case["ids"],sampling_params=options,stream=True):
        now=time.monotonic()-start
        count=int(update["meta_info"]["completion_tokens"])
        if count and first is None:
            first=(now,count)
        if progress is not None and count>=next_update:
            save_json(progress,dict(tokens=count,elapsed_seconds=now,updated=utc()))
            next_update=(count//512+1)*512
        last=update
    elapsed=time.monotonic()-start
    assert first is not None and last is not None
    output=list(last["output_ids"])
    meta=last["meta_info"]
    assert 1<=len(output)<=cap and len(output)==meta["completion_tokens"]
    assert meta["prompt_tokens"]==len(case["ids"]) and meta["num_retractions"]==0
    assert meta.get("cached_tokens",0)==0
    assert (int(meta.get("spec_verify_ct") or 0)>0)==(ARM!="A")
    finish=meta["finish_reason"]
    if hold_eos:
        assert len(output)==cap and finish["type"]=="length"
    else:
        assert not any(t in stops for t in output[:-1])
        if output[-1] in stops:
            assert finish["type"]=="stop" and finish.get("matched") in stops
        else:
            assert finish["type"]=="length" and len(output)==cap
    data=dict(elapsed_seconds=elapsed,first_seconds=first[0],first_tokens=first[1],engine_meta=meta,
              sampling_params=options,end="eos" if finish["type"]=="stop" else "length")
    return output,data


def check_graph():
    bind=read(OUT/"bound.json")
    physical=read(OUT/"physical.json")
    assert bind["gpu"]==backend.GPU and bind["native_dense_bytes"]==0 and bind["speculative"]==(ARM!="A")
    assert physical["graph"] and physical["window"]==16 and physical["basis"]=="native"
    assert physical["leapquant_rank"]==4 and len(physical["layers"])==24
    assert not physical["dense_state"]
    assert physical["speculative_stage_slots"]==(0 if ARM=="A" else 4)
    if ARM!="A":
        route=read(OUT/"target-attention.json")
        assert route["cuda_graph"] and route["path"]=="four causal split-KV decode rows" and not route["deterministic"]
        assert read(OUT/"mtp-weights.json")["shared_embedding"]
        assert read(OUT/"presence.json")["presence"]==1.5
        draft=read(OUT/"draft-cache.json")
        assert {"prefill","decode1","decode2","extend"}<=draft.keys()
        assert all(x["key_dtype"]==x["value_dtype"]=="torch.bfloat16" and x["key_shape"][1:]==[4,256]
                   for x in draft.values())


def certify(path,case,seed,stops,plan_sha):
    result_file=path/"result.json"
    result=read(result_file)
    ids=result["output_ids"]
    assert (result["scope"],result["method"],result["question"],result["seed"])==("formal",ARM,case["id"],seed)
    assert result["gpu"]==backend.GPU and result["plan_sha256"]==plan_sha
    assert result["protocol_sha256"]==PROTOCOL_SHA and result["prompt_sha256_int64le"]==case["prompt_sha"]
    assert result["token_sha256_int64le"]==token_sha(ids) and 1<=len(ids)<=81920 and result["cap"]==81920
    assert result["stop_ids"]==stops and not any(t in stops for t in ids[:-1])
    assert (ids[-1] in stops and result["end"]=="eos") or (len(ids)==81920 and result["end"]=="length" and ids[-1] not in stops)
    if ARM=="D":
        seen=len(case["ids"])+len(ids)
        for i, boundary in enumerate((4096,4096+128),1):
            if seen>boundary+8:
                record=read(path/f"refresh-{i:04d}.json")
                assert record["observers"]==64 and record["block_size"]==128
                assert record["history"]>boundary and len(record["selected_early_by_kv_head"])==4
    seal=path/"validated.json"
    checksum=digest(result_file)
    record=dict(sha256=checksum,protocol_sha256=PROTOCOL_SHA,model="gdn",method=ARM,
                sample=case["id"],scope="formal",seed=seed,token_count=len(ids),finish=result["end"])
    if seal.is_file():
        assert read(seal)==record
    else:
        save_json(seal,record)
    if not (path/"score.json").is_file():
        subprocess.run(["bash",str(backend.PROJECT/"run.sh"),"gdn","score","--record",str(seal)],
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),check=True)
    score=read(path/"score.json")
    assert (score["method"],score["question_id"],score["seed"])==(ARM,case["id"],seed)
    assert score["result_sha256"]==checksum and score["gold_sha256"]==GOLD_SHA
    assert score["scorer_sha256"]==SCORER_SHA
    assert type(score["correct"]) is bool and score["tokens"]==len(ids)


def main():
    import torch
    import sglang
    from sglang.srt.server_args import ServerArgs
    from transformers import AutoTokenizer
    from gdn_speed_fixture import official
    parser=argparse.ArgumentParser()
    parser.add_argument("slot",choices=("0","1"))
    parser.add_argument("block",choices=("gate","0","1","2"))
    args=parser.parse_args()
    slot=int(args.slot)
    gate=args.block=="gate"
    plan_file=ROOT/"plan.json"
    plan_sha=digest(plan_file)
    plan=read(plan_file)
    assert backend.GPU==plan["slots"][args.slot]["gpu"] and backend.MODEL=="gdn"
    assert torch.cuda.device_count()==1 and torch.cuda.get_device_capability()==(8,9)
    assert "GPU-"+str(torch.cuda.get_device_properties(0).uuid).removeprefix("GPU-")==backend.GPU
    assert sglang.__version__=="0.5.19" and torch.__version__=="2.9.1+cu128"
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    protocol,_,protocol_sha=backend.inputs()
    assert protocol_sha==PROTOCOL_SHA and len(protocol["cases"])==30
    sampler=protocol["sampler"]
    tok=AutoTokenizer.from_pretrained(backend.TARGET,local_files_only=True)
    stops=sorted(official().stop_ids(tok))
    assert stops==[248044,248046]
    server_args=backend.flags()
    server_args[server_args.index("--port")+1]=str(32970+slot)
    assert "--disable-radix-cache" in server_args and "--enable-deterministic-inference" not in server_args
    all_args=argparse.ArgumentParser()
    ServerArgs.add_cli_args(all_args)
    config=ServerArgs.from_cli_args(all_args.parse_args(server_args))
    jobs=[] if gate else plan["slots"][args.slot]["blocks"][int(args.block)]["units"]
    for q,seed in jobs:
        case=protocol["cases"][q]
        assert token_sha(case["ids"])==case["prompt_sha"] and case["cap"]==81920
        assert seed in (1,2) and len(case["ids"])+case["cap"]<=backend.CAPACITY
    install()
    save_json(OUT/"manifest.json",dict(started=utc(),scope="gate" if gate else "formal",gpu=backend.GPU,
                                     method=ARM,protocol_sha256=protocol_sha,plan_sha256=plan_sha,
                                     jobs=jobs,argv=server_args,sampler=sampler,torch=torch.__version__,
                                     sglang=sglang.__version__,cuda=torch.version.cuda))
    engine=sglang.Engine(server_args=config)
    try:
        info=engine.get_server_info()
        assert info["context_length"]==82432 and info["max_total_num_tokens"]>=82432
        warm=protocol["cases"]["aime26_01"]
        generate(engine,warm,1,stops,sampler,cap=48,hold_eos=True)
        (OUT/"warmed").touch()
        generate(engine,warm,2,stops,sampler,cap=48,hold_eos=True)
        assert all((OUT/f"request-seed-{i}.json").is_file() for i in (1,2))
        check_graph()
        if gate:
            evidence=dict(method=ARM,gpu=backend.GPU,passed=True,real_cuda_graph=True,seeds=[1,2])
            if ARM!="A":
                assert read(OUT/"prefix-branches.json")["next_outputs_and_all_packed_fields_exact"]
                evidence["verified_rollback_lengths"]=[1,2,3,4]
            if ARM=="D":
                (OUT/"sample").write_text("long")
                sampled,timing=generate(engine,warm,1,stops,sampler,cap=4368,hold_eos=True)
                for path in ("decode1","decode2","extend"):
                    obs=read(OUT/f"read-{path}-long.json")
                    assert obs["physical_slots_verified"] and obs["read_history"]==4096 and obs["full_history"]>4096
                refresh=sorted((OUT/"selection-long").glob("refresh-*.json"))
                assert len(refresh)>=2
                rows=[read(path) for path in refresh]
                assert all(row["observers"]==64 and row["block_size"]==128 for row in rows)
                assert all(b["previous"]==a["history"] and b["history"]>=a["next_due"]
                           for a,b in zip(rows,rows[1:]))
                evidence["rift_refresh_files"]=len(refresh)
                evidence["rift_histories"]=[row["history"] for row in rows]
                evidence["gate_generated"]=len(sampled)
            save_json(OUT/"qualified.json",evidence)
        else:
            for q,seed in jobs:
                case=protocol["cases"][q]
                path=ROOT/"endpoints/formal"/q/str(seed)/ARM
                path.mkdir(parents=True,exist_ok=True)
                if not (path/"result.json").is_file():
                    save_json(path/"start.json",dict(started=utc(),gpu=backend.GPU,arm=ARM,seed=seed,worker=str(OUT)))
                    (OUT/"current-unit").write_text(str(path))
                    print("FORMAL RUN",q,seed,ARM,flush=True)
                    tokens,timing=generate(engine,case,seed,stops,sampler,progress=path/"progress.json")
                    save_json(path/"result.json",dict(model="gdn",method=ARM,scope="formal",question=q,seed=seed,
                         cap=case["cap"],gpu=backend.GPU,prompt_count=len(case["ids"]),plan_sha256=plan_sha,
                         prompt_sha256_int64le=case["prompt_sha"],protocol_sha256=protocol_sha,worker=str(OUT),
                         output_ids=tokens,token_sha256_int64le=token_sha(tokens),stop_ids=stops,
                         raw_text=tok.decode(tokens,skip_special_tokens=True),
                         raw_text_with_special=tok.decode(tokens,skip_special_tokens=False),**timing))
                certify(path,case,seed,stops,plan_sha)
                (OUT/"current-unit").unlink(missing_ok=True)
                print("FORMAL SCORED",q,seed,ARM,flush=True)
    finally:
        engine.shutdown()
    save_json(OUT/"complete.json",dict(method=ARM,gpu=backend.GPU,gate=gate,jobs=len(jobs)))


if __name__=="__mp_main__":
    install()
elif __name__=="__main__":
    main()
