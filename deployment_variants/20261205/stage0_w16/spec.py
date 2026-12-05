"""Run native NEXTN on/off in fresh SGLang processes, then compare the same target's outputs."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
PARENT=Path(os.environ["STAGE0_PARENT"])
OUT=Path(os.environ["STAGE0_OUT"])/"spec"
KIND=os.environ["STAGE0_MODEL"]
sys.path[:0]=[str(HERE),str(PARENT)]
if KIND=="kda":sys.path.insert(0,str(PARENT.parent/"control"))


def write(path,data):
    from study import save_json
    save_json(path,data)


def short_run():
    from transformers import AutoTokenizer
    from study import read,panel
    from sglang.srt.server_args import ServerArgs
    import sglang
    import spec_adapter
    spec_adapter.install()
    evidence=Path(os.environ["STAGE0_SPEC_EVIDENCE"])
    audit=os.environ["STAGE0_SPEC_AUDIT"]=="1"
    on=os.environ["STAGE0_SPEC_ON"]=="1"
    if KIND=="gdn":
        parent=read(PARENT/"run/gdn_cuda_graph/qualification/runtime.json")
        args=list(parent["args"])
        model=args[args.index("--model-path")+1]
    else:
        parent=read(PARENT/"run/kda_cuda_graph/qualification/runtime.json")
        model=parent["checkpoint"]
        args=list(parent["common_server_args"])+["--model-path",model]
    assert parent["gpu"]==os.environ["STAGE0_UUID"]
    for flag,value in (("--context-length","2048"),("--max-total-tokens","2048")):
        args[args.index(flag)+1]=value
    if on:
        draft=model if KIND=="gdn" else str(PARENT.parent/"stage0-w16-20261203"/"draft-ling"/"draft-view")
        args+=["--speculative-algorithm","NEXTN","--speculative-draft-model-path",draft,
               "--speculative-num-steps","3","--speculative-eagle-topk","1","--speculative-num-draft-tokens","4",
               "--speculative-accept-threshold-single","1.0","--speculative-accept-threshold-acc","1.0"]
    parser=argparse.ArgumentParser()
    ServerArgs.add_cli_args(parser)
    cfg=ServerArgs.from_cli_args(parser.parse_args(args))
    tok=AutoTokenizer.from_pretrained(model,trust_remote_code=KIND=="kda",local_files_only=True)
    docs=[d for d in panel() if d["role"]=="holdout"][:2]
    inputs=[tok(d["text"],add_special_tokens=False).input_ids[:length] for d,length in zip(docs,[96,256])]
    assert [len(t) for t in inputs]==[96,256]
    engine=sglang.Engine(server_args=cfg)
    try:
        # Prewarm outside wall-time measurements and outside diagnostic capture.
        engine.generate(input_ids=inputs[0][:48],sampling_params=dict(max_new_tokens=12,temperature=0,ignore_eos=True))
        binding=read(evidence/"bound.json")
        assert binding["speculative"]==on and binding["native_dense_bytes"]==0 and binding["gpu"]==os.environ["STAGE0_UUID"]
        rows=[]
        repeats=1 if audit else 3
        for repeat in range(repeats):
            for i,ids in enumerate(inputs[:1] if audit else inputs):
                params=dict(max_new_tokens=64 if audit else 128,temperature=0 if audit else 1.0,
                            top_p=.95,top_k=20,presence_penalty=1.5 if KIND=="gdn" else 0.0,
                            repetition_penalty=1.0,sampling_seed=1+repeat,ignore_eos=True)
                marker=evidence/"record"
                if audit:marker.touch(exist_ok=False)
                started=time.perf_counter()
                try:res=engine.generate(input_ids=ids,sampling_params=params)
                finally:
                    elapsed=time.perf_counter()-started
                    if audit:marker.unlink(missing_ok=True)
                meta=res["meta_info"]
                tokens=list(res["output_ids"])
                assert len(tokens)==meta["completion_tokens"]==params["max_new_tokens"]
                row=dict(document=docs[i]["id"],prompt_ids=ids,output_ids=tokens,params=params,
                         wall_seconds=elapsed,committed_tps=len(tokens)/elapsed)
                if on:
                    rounds=meta["spec_verify_ct"]
                    assert rounds>0
                    row.update(verify_rounds=rounds,accepted=meta["spec_num_correct_drafts"],
                               proposed=meta["spec_num_proposed_drafts"],committed_per_round=len(tokens)/rounds)
                rows.append(row)
        write(evidence/"result.json",dict(model=KIND,target=model,device=parent["gpu"],short_context=2048,
              cuda_args=args,audit=audit,native_mtp=on,rows=rows))
    finally:engine.shutdown()


def gate():
    import numpy as np
    from study import read
    base,trial=(OUT/name for name in ("audit-off","audit-on"))
    a,b=(read(p/"result.json")["rows"][0] for p in (base,trial))
    assert (a["prompt_ids"],a["output_ids"])==(b["prompt_ids"],b["output_ids"]), "strict greedy outputs diverged"
    branches=read(trial/"prefix-branches.json")
    assert branches["accepted_input_lengths"]==[1,2,3,4] and branches["next_outputs_and_all_packed_fields_exact"]
    rounds=read(trial/"rounds.json")["rounds"]
    assert rounds and any(r["clock"]>=17 for r in rounds)
    limit=len(a["output_ids"])
    def logits(folder):
        result={}
        for path in sorted(folder.glob("logits-*.npy")):
            start=int(path.stem.split("-")[1])
            for i,row in enumerate(np.load(path,allow_pickle=False)):
                assert start+i not in result
                result[start+i]=row
        assert set(range(limit))<=set(result)
        return result
    left,right=logits(base),logits(trial)
    import hashlib
    label="0B" if KIND=="gdn" else "0D"
    known=read(OUT.parent/"positions.json")["positions"][label][0]["logits"]
    assert hashlib.sha256(left[0].tobytes()).hexdigest()==known, "short-test prefill logits differ from the admitted W16 model"
    errors=[]
    for i in range(limit):
        v,w=left[i],right[i]
        rel=float(np.linalg.norm(v-w)/max(np.linalg.norm(v),1e-8))
        errors.append(rel)
        assert np.isfinite(rel) and rel<=.005 and int(v.argmax())==int(w.argmax()),("target logits",i,rel)
    conv_steps=[]
    for f in sorted(trial.glob("conv-*.npz")):
        step=int(f.stem.split("-")[1])
        if step>=limit:continue
        with np.load(f,allow_pickle=False) as after,np.load(base/f.name,allow_pickle=False) as oracle:
            for key in oracle.files:
                x,y=oracle[key],after[key]
                rel=float(np.linalg.norm(x-y)/max(np.linalg.norm(x),1e-8))
                assert np.isfinite(rel) and rel<=.005,("committed convolution",step,key,rel)
        conv_steps.append(step)
    assert max(conv_steps)>=17
    write(OUT/"verification.json",dict(positions=limit,all_greedy_tokens_matched=True,
          formal_target_prefill_sha256=known,max_relative_logits_l2=max(errors),conv_checked_at=conv_steps,
          branch_test=branches,rounds=rounds))


def run_one(name):
    folder=OUT/name
    folder.mkdir(parents=True,exist_ok=False)
    env=dict(os.environ,STAGE0_SPEC_EVIDENCE=str(folder),STAGE0_SPEC_AUDIT=str(int(name.startswith("audit"))),
             STAGE0_SPEC_ON=str(int(name.endswith("on"))))
    with (folder/"engine.log").open("xb") as log:
        proc=subprocess.Popen([sys.executable,"-u","-B",str(HERE/"spec.py"),"--engine"],env=env,stdout=log,stderr=subprocess.STDOUT)
        peak=0
        while proc.poll() is None:
            used=subprocess.check_output(["nvidia-smi","-i",env["STAGE0_UUID"],"--query-gpu=memory.used",
                                          "--format=csv,noheader,nounits"],text=True)
            peak=max(peak,int(used.strip()))
            try:proc.wait(timeout=.5)
            except subprocess.TimeoutExpired:pass
        write(folder/"exit.json",dict(returncode=proc.returncode,device_peak_sampled_MiB=peak))
        if proc.returncode:raise RuntimeError((name,proc.returncode,str(folder/"engine.log")))


def main():
    from study import read
    assert os.environ["STAGE0_SLOT"]==("a" if KIND=="gdn" else "gpu2")
    OUT.mkdir(exist_ok=True,parents=True)
    t0=time.monotonic()
    try:
        for name in ("audit-off","audit-on"):run_one(name)
        gate()
        for name in ("timed-off","timed-on"):run_one(name)
        off,on=[read(OUT/n/"result.json")["rows"] for n in ("timed-off","timed-on")]
        assert [(r["prompt_ids"],r["params"]) for r in off]==[(r["prompt_ids"],r["params"]) for r in on]
        def tps(rows):return sum(len(r["output_ids"]) for r in rows)/sum(r["wall_seconds"] for r in rows)
        write(OUT/"passed.json",dict(group="0F" if KIND=="gdn" else "0H",off_tps=tps(off),on_tps=tps(on),
              speedup=tps(on)/tps(off),accepted=sum(r["accepted"] for r in on),proposed=sum(r["proposed"] for r in on),
              verify_rounds=sum(r["verify_rounds"] for r in on),
              paired_runs=len(off),real_native_mtp=True,wall_seconds=time.monotonic()-t0))
    except Exception as e:
        write(OUT/"failure.json",dict(reason=repr(e),elapsed=time.monotonic()-t0))
        raise


if __name__=="__mp_main__" and "STAGE0_SPEC_EVIDENCE" in os.environ:
    from spec_adapter import install
    install()
elif __name__=="__main__":
    if "--engine" in sys.argv:short_run()
    else:main()
