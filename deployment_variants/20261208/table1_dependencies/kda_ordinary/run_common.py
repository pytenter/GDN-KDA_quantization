"""Shared entry points for the two execution rounds."""

import os
from pathlib import Path
import subprocess
import sys

from archive import BASE, NATIVE, PROTOCOL, digest, hashes, load, verified_protocol
from records import ROOT, location, paused_r128, plan, save, utc, validate

SLOT=os.environ["LING720_SLOT"]
ROUND=int(os.environ["LING720_ROUND"])
MODE=os.environ["LING720_MODE"]
ATTEMPT=Path(os.environ["STAGE0_SPEC_EVIDENCE"])
GPU=os.environ["CUDA_VISIBLE_DEVICES"]
LQ=BASE/"leapquant-w16-256k-20261204"


def common_args():
    source=Path((LQ/"slots"/SLOT/"current").read_text().strip())/"runtime.json"
    runtime=load(source)
    assert runtime["gpu"]==GPU
    return list(runtime["args"]),digest(source)


def setup():
    import torch
    cfg=load(ROOT/"campaign.json")
    assert cfg["gpu"][SLOT]==GPU and torch.cuda.device_count()==1
    assert "GPU-"+str(torch.cuda.get_device_properties(0).uuid).removeprefix("GPU-")==GPU
    assert torch.cuda.get_device_capability()==(8,9)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    target=load(BASE/"ops/models-ready.json")
    assert target["gpu"]==GPU and target["slot"]==SLOT
    assert digest(Path(target["target"])/"model.safetensors.index.json")=="84ef9fe8ef967eeb0545deb1d23c0ce54e86e6b18fa943a7903d7354a79f9cf9"
    source = {name:digest(ROOT/"source"/name) for name in ("archive.py","records.py","run_common.py","ordinary.py")}
    from hashlib import sha256
    import json
    source_sha=sha256(json.dumps(source,sort_keys=True).encode()).hexdigest()
    return verified_protocol(),target,source,source_sha


def manifest(protocol, args, reference, source, source_sha, **fields):
    import sglang, torch, triton
    jobs = plan(ROUND,SLOT,MODE)
    assert len(jobs)==load(ROOT/"campaign.json")["planned_per_slot"][MODE]
    doc=dict(slot=SLOT,round=ROUND,config=MODE,gpu=GPU,gpu_name=torch.cuda.get_device_name(),
        torch=torch.__version__,sglang=sglang.__version__,triton=triton.__version__,
        cuda=torch.version.cuda,protocol_sha256=PROTOCOL,campaign_sha256=digest(ROOT/"campaign.json"),
        config_source_sha256=source_sha,source=source,base_runtime_sha256=reference,
        argv=args,jobs=jobs,started_utc=utc(),sampling=protocol["sampler"],**fields)
    save(ATTEMPT/"manifest.json",doc,immutable=True)


def run_jobs(protocol, source_sha, produce):
    assert load(ATTEMPT/"qualified.json")["passed"]
    hashes_for_run=dict(manifest_sha256=digest(ATTEMPT/"manifest.json"),qual_sha256=digest(ATTEMPT/"qualified.json"),
                       config_source_sha256=source_sha,campaign_sha256=digest(ROOT/"campaign.json"))
    receipt={}
    jobs=plan(ROUND,SLOT,MODE)
    for mode,q,seed in jobs:
        case=protocol["cases"][q]
        dest=location(ROUND,SLOT,mode,q,seed)
        parent=paused_r128(SLOT,ROUND,mode,q,seed,protocol)
        if parent is not None:
            assert not (dest/"result.json").exists()
            print("REUSED SCORED",mode,q,seed,flush=True)
            receipt[f"{q}/{seed}"]=parent["score_sha256"]
            continue
        dest.mkdir(parents=True,exist_ok=True)
        result=dest/"result.json"
        save(ATTEMPT/"current.json",dict(question=q,seed=seed,config=mode))
        if not result.is_file():
            print("GENERATE",mode,q,seed,flush=True)
            (ATTEMPT/"current-unit").write_text(str(dest)+"\n")
            try:
                r=produce(case,seed,dest)
                # The archived runners retain upstream metadata separately.
                assert r["requested_seed"]==seed
                tokens=r["output_ids"]
                r.update(slot=SLOT,round=ROUND,config=mode,question=q,seed=seed,gpu=GPU,
                    attempt=str(ATTEMPT),protocol_sha256=PROTOCOL,cap=case["cap"],
                    prompt_sha256=case["prompt_sha"],output_sha256=hashes(tokens),**hashes_for_run)
                save(result,r,immutable=True)
            except Exception as exc:
                save(dest/"failure.json",dict(phase="generation",attempt=str(ATTEMPT),
                    cause=repr(exc),utc=utc()))
                raise
            finally:
                (ATTEMPT/"current-unit").unlink(missing_ok=True)
        bound=validate(dest,SLOT,ROUND,mode,q,seed,protocol,source_sha)
        if "correct" not in bound:
            p=subprocess.run([sys.executable,"-B",str(ROOT/"source/records.py"),"score",SLOT,str(ROUND),mode,q,str(seed)],
                env=dict(os.environ,CUDA_VISIBLE_DEVICES="",TOKENIZERS_PARALLELISM="false"))
            if p.returncode:
                save(dest/"failure.json",dict(phase="scoring",attempt=str(ATTEMPT),
                    exit_code=p.returncode,utc=utc()))
                continue
            bound=validate(dest,SLOT,ROUND,mode,q,seed,protocol,source_sha)
        print("SCORED",mode,q,seed,flush=True)
        receipt[f"{q}/{seed}"]=bound["score_sha256"]
    if len(receipt)!=len(jobs):
        raise RuntimeError(f"scoring gaps in {MODE}: {len(jobs)-len(receipt)}")
    save(ATTEMPT/"complete.json",dict(scored=len(receipt),records=receipt,completed_at=utc()))
