"""Gold-free endpoint manifests. Question keys are independent of sampler keys."""
import argparse
import array
import hashlib
import json
import sys
from pathlib import Path
from study import ARCH,EXP,HOME,ROOT,digest,read,save_json

LING_TAG="LING_SGLANG_DENSE_AIME26_LAST20_256K_SINGLESEED_V1"
LING_REPO=HOME/"worktrees/ling-sglang-dense-aime26-last20-256k-singleseed-v1"
LING_HISTORY=LING_REPO/"experiments"/LING_TAG
LING_RUN=EXP/"ling-four-codec-aime26-formal-01/LING_KDA_GROUP32_FOUR_CODEC_AIME26_256K_SEED1_V1"
KDA_CONTEXT = 176 * 1024
KDA_RESERVE = 512
FIRST_SEEDS={"gdn":[1,2],"kda":[1]}
FORMAL={"gdn":["H8","H_col_16","H_row_c_16","FP","I8","H_col_random11939","H_row_c_random11939","DAMP16"],
        "kda":["H8","H_row_r_16","DAMP16","H_G32_16","FP","I8","H_row_r_random11939","H_G32_8","SR_G32_8"]}


def ints_sha(ids):
    a=array.array("q",ids)
    if sys.byteorder!="little":a.byteswap()
    return hashlib.sha256(a.tobytes()).hexdigest()


def content_sha(obj):
    return hashlib.sha256(json.dumps(obj,ensure_ascii=False,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def protocol(kind):
    if kind=="gdn":
        file=ARCH/"inputs/AIME26_CANONICAL30_SEED1.json"
        o=read(file)
        assert o["gold_present"] is False and len(o["items"])==30
        cases={}
        for n,r in enumerate(o["items"],1):
            ids=r["input_ids"];key=r["sample_id"]
            assert key==r["problem_id"]==f"aime26_{n:02}" and ints_sha(ids)==r["input_ids_sha256_int64le"]
            cases[key]=dict(id=key,ordinal=n,ids=ids,prompt_sha=ints_sha(ids),cap=81920)
        sampler=dict(temperature=1.,top_p=.95,top_k=20,presence_penalty=1.5,presence_scope="generated IDs only",
                     pytorch_rng="device-specific Generator, reset at each question and arm",source_sha256=digest(ARCH/"source/official_sampler.py"))
        sources={str(file):digest(file)}
    elif kind=="kda":
        file=LING_HISTORY/"configs/frozen_eval_config.json";config=read(file)
        assert config["context_length"]==262144 and config["generation_seed"]==1
        assert config["question_ids"]==[f"aime26_{n:02}" for n in range(11,31)]
        # Match the independent original last-20 manifest by ID and prompt hash.
        # Select protocol fields only; do not send its answer field to a model runner.
        historical_file=LING_HISTORY/"manifests/eval_samples.jsonl"
        historic={r["question_id"]:r["input_ids_hash"] for r in
                    (json.loads(line) for line in historical_file.read_text().splitlines() if line.strip())}
        cases={};sources={str(file):digest(file),str(historical_file):digest(historical_file)}
        for key in config["question_ids"]:
            path=LING_RUN/"fixtures/questions"/(key+".json");r=read(path);ids=r["input_ids"]
            assert r["question_id"]==key and r["gold_in_worker_fixture"] is False
            assert historic[key]==r["input_ids_SHA256"]
            assert r["prompt_tokens"]==len(ids) and r["max_new_tokens"]==262144-len(ids)-512==config["per_sample_max_new_tokens"][key]
            assert hashlib.sha256(r["prompt_text"].encode()).hexdigest()==r["prompt_text_UTF8_SHA256"]
            assert hashlib.sha256(json.dumps(ids,separators=(",",":")).encode()).hexdigest()==r["input_ids_SHA256"]
            cases[key]=dict(id=key,ordinal=int(key[-2:]),ids=ids,prompt_sha=ints_sha(ids),prompt=r["prompt_text"],cap=KDA_CONTEXT-len(ids)-KDA_RESERVE)
            sources[str(path)]=digest(path)
        sampler=dict(temperature=1.,top_p=.95,top_k=20,repetition_penalty=1.,backend="SGLang PyTorch deterministic",EOS=156895)
    else:raise ValueError(kind)
    meta=dict(model=kind,source_sha256=sources,cases=cases,sampler=sampler,historical_seeds=FIRST_SEEDS[kind],formal_methods=FORMAL[kind])
    if kind=="kda":
        meta.update(cohort="kda_176k",context_length=KDA_CONTEXT,reserve_tokens=KDA_RESERVE,
                    parent_protocol_sha256=digest(ROOT/"parent_256k_protocol.json"))
    return meta


def freeze(kind):
    out=ROOT/"run"/kind/"endpoint_protocol.json";meta=protocol(kind)
    meta["frozen_masks"]=digest(ROOT/"run"/kind/"fit/masks_frozen.json")
    if out.exists():
        assert read(out)==meta
    else:save_json(out,meta)
    return meta


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("model",choices=tuple(FIRST_SEEDS));m=p.parse_args().model
    data=freeze(m);print(m,len(data["cases"]),content_sha(data))
