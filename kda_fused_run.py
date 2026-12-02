"""Verified continuation of the frozen Ling 256K, last-20, seed-1 SGLang panel."""
import argparse
import importlib.util
import os
from pathlib import Path
import time

from endpoint_protocol import content_sha,FORMAL
from generate import definition,define_jobs
from kda_fast_state import FusedBank
from kda_fused_audit import qualify
from ling_bench import ling
from study import ROOT,KMODEL,digest,read,save_json

BASE=ROOT/"run/kda"
NEW=ROOT/"run/kda_fused"
QUAL=NEW/"qualification"


def identity():
    sources=("kda_fast_state.py","kda_fused_run.py","kda_fused_audit.py","kda_kernel_check.py","kda_fused.sh",
             "ling_bench.py","mixed.py","generate.py","plans.py","endpoint_protocol.py","run.sh")
    native=Path(importlib.util.find_spec("sglang").origin).parent
    paths=("kernels/ops/attention/fla/fused_recurrent.py","kernels/ops/attention/fla/op.py",
           "srt/layers/attention/linear/kernels/kda_triton.py","srt/layers/attention/linear/kda_backend.py",
           "srt/sampling/sampling_params.py","srt/batch_invariant_ops/batch_invariant_ops.py","benchmark/one_batch.py")
    items={s:digest(ROOT/s) for s in sources}
    items.update({"sglang/"+s:digest(native/s) for s in paths})
    items["protocol"]=digest(BASE/"endpoint_protocol.json")
    items["masks"]=digest(BASE/"fit/masks_frozen.json")
    items["checkpoint_manifest"]=digest(BASE/"checkpoint_manifest.json")
    return dict(backend_id="ling-kda-v-recurrent-writeback-"+content_sha(items),source_sha256=items,
                decode_backend="single Triton kernel per mixed KDA layer; native FP-state control",
                prefill_backend="original SGLang chunk and original end-of-prefill commit")


def admitted(meta):
    evidence=read(QUAL/"qualified.json")
    assert evidence["backend_id"]==meta["backend_id"] and evidence["protocol_sha256"]==meta["source_sha256"]["protocol"]
    for f,k in (("fixture","fixture_sha256"),("token_replay","token_replay_sha256"),("speed","speed_sha256")):
        assert digest(QUAL/(f+".json"))==evidence[k]


def verify_smokes(meta):
    rows={}
    protocol=definition("kda")
    for case,label,seed in define_jobs("kda",protocol,"smoke",None,None,None):
        rel=Path("endpoints/smoke")/case["id"]/str(seed)/label
        old=read(BASE/rel/"result.json");fresh=read(NEW/rel/"result.json")
        for directory,data in ((BASE,old),(NEW,fresh)):
            proof=read(directory/rel/"validated.json")
            assert proof["sha256"]==digest(directory/rel/"result.json") and proof["protocol_sha256"]==meta["source_sha256"]["protocol"]
        assert fresh["runtime"]["backend_id"]==meta["backend_id"]
        keys=("output_ids","token_sha256_int64le","end","stop_ids","cap","prompt_sha256_int64le","seed","next_reads_per_layer","writes_per_layer")
        if any(old[k]!=fresh[k] for k in keys):
            raise ValueError(("free-generation smoke differs",label))
        rows[label]=dict(tokens=len(old["output_ids"]),token_sha256=old["token_sha256_int64le"],end=old["end"],
                         original=digest(BASE/rel/"result.json"),fused=digest(NEW/rel/"result.json"))
    assert set(rows)==set(FORMAL["kda"])
    save_json(QUAL/"free_smoke.json",dict(backend_id=meta["backend_id"],methods=rows))


def main(action,labels=None,questions=None,seeds=None):
    proto=definition("kda")
    NEW.mkdir(exist_ok=True)
    old_manifest=BASE/"endpoint_protocol.json"
    if not (NEW/"endpoint_protocol.json").exists():save_json(NEW/"endpoint_protocol.json",proto)
    assert digest(old_manifest)==digest(NEW/"endpoint_protocol.json")
    meta=identity()
    if action=="qualify":
        ling(action,[],bank_type=FusedBank,metadata=meta,prepare=qualify)
        return
    admitted(meta)
    if action=="smoke":
        jobs=list(define_jobs("kda",proto,action,labels,questions,seeds))
        ling(action,jobs,bank_type=FusedBank,metadata=meta,output_base=NEW)
        if not any((labels,questions,seeds)):verify_smokes(meta)
        return
    verify_smokes(meta)
    jobs=list(define_jobs("kda",proto,"formal",labels,questions,seeds))
    previous={}
    for row,label,seed in jobs:
        path=BASE/"endpoints/formal"/row["id"]/str(seed)/label
        if (path/"validated.json").exists():
            record=read(path/"result.json")
            cert=read(path/"validated.json")
            stamp=digest(path/"result.json")
            assert cert["sha256"]==read(path/"score.json")["result_sha256"]==stamp
            assert cert["protocol_sha256"]==meta["source_sha256"]["protocol"] and record["prompt_sha256_int64le"]==row["prompt_sha"]
            assert [record[k] for k in ("question","method","seed","cap")]==[row["id"],label,seed,row["cap"]]
            previous[str(path.relative_to(BASE))]=dict(result_sha256=stamp,backend=record["runtime"].get("backend_id","original SGLang KDA"))
    receipt=NEW/"handover"/"continued.json"
    if not receipt.exists():
        save_json(receipt,dict(backend_id=meta["backend_id"],existing_records=previous,total_units=len(jobs)))
    else:assert read(receipt)["backend_id"]==meta["backend_id"]
    active=NEW/"handover/active_backend.json"
    if not active.exists():
        save_json(active,dict(backend_id=meta["backend_id"],qualified_sha256=digest(QUAL/"qualified.json"),
                  smoke_sha256=digest(QUAL/"free_smoke.json"),utc=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())))
    else:assert read(active)["backend_id"]==meta["backend_id"]
    ling("formal",jobs,bank_type=FusedBank,metadata=meta)


if __name__=="__main__":
    arg=argparse.ArgumentParser()
    arg.add_argument("action",choices=("qualify","smoke","formal","generate"))
    arg.add_argument("--mode",choices=("smoke","formal"))
    arg.add_argument("--methods",nargs="+")
    arg.add_argument("--questions",type=int,nargs="+")
    arg.add_argument("--seeds",type=int,nargs="+")
    opts=arg.parse_args()
    if (opts.action=="generate") != (opts.mode is not None):arg.error("--mode belongs to generate")
    main(opts.mode or opts.action,opts.methods,opts.questions,opts.seeds)
    if opts.action=="generate" and opts.mode=="formal" and not opts.methods and not opts.questions:
        os.execl("/bin/bash","bash",str(ROOT/"close_panel.sh"),"kda")
