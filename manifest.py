"""Verify weights against existing byte manifests and record the live model/source provenance."""
import argparse
import os
import subprocess
from study import ARCH,EXP,KMODEL,QMODEL,ROOT,digest,read,save_json
from endpoint_protocol import LING_REPO,LING_HISTORY,LING_RUN

def version(path):
    p=subprocess.run(["git","-C",str(path),"rev-parse","HEAD"],capture_output=True,text=True)
    if p.returncode:return None
    return p.stdout.strip()

def main(kind):
    if kind=="gdn":
        model=QMODEL
        src=EXP/"QWEN_GDN_BUTTERFLY_PAIRED_AIME25_20261126_V1/protocol.json"
        frozen=read(src)["model_files"]
        code={str(p):digest(p) for p in [ARCH/"source/official_sampler.py",ARCH/"source/physical_bank.py",
             ARCH/"vendor/historical_h128.py"] if p.is_file()}
        repo=ARCH
    else:
        model=KMODEL
        src=EXP/"LING_KDA_GROUP32_FOUR_CODEC_AIME26_256K_SEED1_V1/MODEL_SHARD_ACTUAL_SHA256.json"
        frozen={r["name"]:r["SHA256"] for r in read(src)["shards"]}
        code={str(p):digest(p) for p in (KMODEL/"modeling_bailing_moe_v3.py",
            LING_REPO/"experiments/aime26/sglang_kda_runtime_patch.py",LING_HISTORY/"configs/frozen_eval_config.json",
            LING_RUN/"control/REAL_MODEL_EXECUTION_CONTRACT.json")}
        repo=LING_REPO
    actual={}
    for name,expected in sorted(frozen.items()):
        if digest(model/name)!=expected:raise ValueError((model,name,"checkpoint changed"))
        actual[name]=expected
    for name in ("config.json","tokenizer.json","tokenizer_config.json","model.safetensors.index.json"):
        if name not in actual:actual[name]=digest(model/name)
    model_index=read(model/"model.safetensors.index.json")
    assert set(model_index["weight_map"].values())<=set(actual)
    save_json(ROOT/"run"/kind/"checkpoint_manifest.json",dict(model=str(model),model_git=version(model),
        new_study_identity="source file SHA-256",historical_code_tree=str(repo),historical_code_commit=version(repo),
        historical_manifest_sha256=digest(src),checked_files=actual,upstream_sources=code))
    print("verified checkpoint",kind,len(actual),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("kind",choices=("kda","gdn"));main(p.parse_args().kind)
