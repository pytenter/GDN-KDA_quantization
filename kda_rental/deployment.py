"""Pack the frozen Ling inputs, and create separate, audited deployment copies for the two rental GPUs."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tarfile

HOME_ROOT=Path("/srv/recurrent-assets")
EXPERIMENT=HOME_ROOT/"experiments/GDN_KDA_HADAMARD_MIXED_WRITEBACK_20261128"
COHORT=EXPERIMENT/"cohorts/kda_176k"
RENTAL=Path("/srv/recurrent-rental/kda-176k-20261201")
ARCH=HOME_ROOT/"experiments/QWEN_GDN_BUTTERFLY_H_I_OUTLIER_AIME26_20261103_V1/releases/METADATA_FIX_V2"
HIST=HOME_ROOT/"worktrees/ling-sglang-dense-aime26-last20-256k-singleseed-v1/experiments/LING_SGLANG_DENSE_AIME26_LAST20_256K_SINGLESEED_V1"
CONTRACT=HOME_ROOT/"experiments/ling-four-codec-aime26-formal-01/LING_KDA_GROUP32_FOUR_CODEC_AIME26_256K_SEED1_V1/control/REAL_MODEL_EXECUTION_CONTRACT.json"
ORIGINAL_UUID="ea000002-0000-4000-8000-000000000002"
UUIDS=["GPU-ea000003-0000-4000-8000-000000000003","GPU-ea000004-0000-4000-8000-000000000004"]
PROTOCOL="a8aa9173384e41c0ebff7901aa633f34a37f309fc24eeba95dfebe0bd8903665"

def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for data in iter(lambda:f.read(8<<20),b""):
            h.update(data)
    return h.hexdigest()

def read(path):
    return json.loads(path.read_bytes())

def write(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+".tmp")
    temp.write_text(json.dumps(obj,ensure_ascii=False,sort_keys=True)+"\n")
    temp.replace(path)

def pack(out):
    build=read(COHORT/"build.json")
    assert build["protocol_sha256"]==PROTOCOL==sha(COHORT/"run/kda/endpoint_protocol.json")
    entries={}
    def add(p,name):
        assert p.is_file() and name not in entries, (p,name)
        entries[name]=p
    for name,h in build["source_sha256"].items():
        assert sha(COHORT/name)==h
        add(COHORT/name,"template/"+name)
    for p in [COHORT/"build.json",COHORT/"parent_256k_protocol.json",COHORT/"run/kda/endpoint_protocol.json",
              COHORT/"run/kda/checkpoint_manifest.json",COHORT/"run/kda/qualification/real_model.json",
              COHORT/"run/kda/replay/complete.json",COHORT/"run/kda/fixed/complete.json",
              COHORT/"timing_reference_256k/validated.json",COHORT/"timing_reference_256k/result.json",
              *sorted((COHORT/"run/kda/fit").glob("layer_*.pt")),COHORT/"run/kda/fit/masks_frozen.json",
              *sorted((COHORT/"run/kda/reference").glob("*.json"))]:
        add(p,"template/"+p.relative_to(COHORT).as_posix())
    for seal in sorted((COHORT/"run/kda/endpoints/smoke").glob("*/*/*/validated.json")):
        assert read(seal)["sha256"]==sha(seal.parent/"result.json")
        for p in (seal,seal.parent/"result.json"):
            add(p,"template/"+p.relative_to(COHORT).as_posix())
    for n in ("qualified","token_replay","speed","free_smoke","fixture"):
        add(COHORT/("run/kda_fused/qualification/"+n+".json"),"reference_4090/"+n+".json")
    for p in (CONTRACT, HIST/"configs/frozen_eval_config.json", HIST/"manifests/aime26_frozen_source.jsonl",
            HIST/"aime26_scorer_v4.py", ARCH/"inputs/CALIBRATION_RAW_TEXTS.jsonl"):
        add(p,"assets/"+p.relative_to(HOME_ROOT).as_posix())
    md=HOME_ROOT/"models/Ling-3.0-tiny"
    for p in md.iterdir():
        if p.is_file() and p.suffix in (".json",".py",".jinja",".md"):
            add(p,"assets/"+p.relative_to(HOME_ROOT).as_posix())
    out.mkdir(parents=True,exist_ok=True)
    manifest=out/"inputs_manifest.json"
    write(manifest,{k:sha(v) for k,v in entries.items()})
    with tarfile.open(out/"inputs.tgz.part","w:gz",compresslevel=3,dereference=True) as tar:
        for name,p in entries.items():
            tar.add(p,arcname=name,recursive=False)
        tar.add(manifest,arcname="ops/inputs_manifest.json")
    (out/"inputs.tgz.part").replace(out/"inputs.tgz")
    (out/"inputs.sha256").write_text(sha(out/"inputs.tgz")+"  inputs.tgz\n")

def replace_one(text,a,b):
    if text.count(a)!=1:raise RuntimeError("unexpected original routing in "+a)
    return text.replace(a,b)

def install():
    index=read(RENTAL/"ops/inputs_manifest.json")
    for name,h in index.items():
        assert sha(RENTAL/name)==h,name
    source=RENTAL/"template"
    origin=read(source/"build.json")
    for slot,uuid in enumerate(UUIDS):
        dest=RENTAL/("slot"+str(slot))
        note=dest/"deployment.json"
        if note.is_file():
            meta=read(note)
            assert meta["uuid"]==uuid and all(sha(dest/name)==v for name,v in meta["source_sha256"].items())
            continue
        if dest.exists():
            raise RuntimeError("unfinished deployment needs inspection: "+str(dest))
        scratch=RENTAL/("slot"+str(slot)+".preparing")
        shutil.copytree(source,scratch)
        for name in ("kda_fused.sh","run.sh","ling_bench.py","kda_kernel_check.py","kda_fused_audit.py"):
            p=scratch/name
            text=p.read_text()
            if name.endswith(".py"):
                text=replace_one(text,'"'+ORIGINAL_UUID+'"','"'+uuid.removeprefix("GPU-")+'"')
                if name=="ling_bench.py":
                    text=replace_one(text,'"--port","32478"','"--port","'+str(32678+slot*100)+'"')
            else:
                text=replace_one(text,"export CUDA_VISIBLE_DEVICES=GPU-"+ORIGINAL_UUID,"export CUDA_VISIBLE_DEVICES="+uuid)
                if name=="run.sh":
                    text=replace_one(text,"py=/srv/recurrent-assets/.conda/envs/ling-kda/bin/python",
                                     "py=/srv/recurrent-assets/.conda/envs/ling-sglang-aime26/bin/python")
            p.write_text(text)
        final_hashes={name:sha(scratch/name) for name in origin["source_sha256"]}
        changed=sorted(n for n,h in final_hashes.items() if h!=origin["source_sha256"][n])
        assert changed==sorted(["kda_fused.sh","run.sh","ling_bench.py","kda_kernel_check.py","kda_fused_audit.py"])
        write(scratch/"deployment.json",{"slot":slot,"uuid":uuid,"source_sha256":final_hashes,
              "parent_source_sha256":origin["source_sha256"],"resource_changes":changed,"protocol_sha256":PROTOCOL,
              "parent_qualified_sha256":sha(RENTAL/"reference_4090/qualified.json")})
        scratch.rename(dest)

if __name__=="__main__":
    arg=argparse.ArgumentParser()
    arg.add_argument("action",choices=["pack","install"])
    arg.add_argument("directory",nargs="?",type=Path)
    args=arg.parse_args()
    if args.action=="pack":pack(args.directory)
    else:install()

