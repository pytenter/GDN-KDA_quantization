"""Re-decode only validated endpoint trials on CPU with the two historical, pinned AIME assets."""
import argparse
import importlib.util
import json
import os
import sys
from study import ARCH,ROOT,QMODEL,KMODEL,digest,read,save_json
from endpoint_protocol import LING_HISTORY,ints_sha

def score(kind,only=None,sglang=False):
    assert os.environ.get("CUDA_VISIBLE_DEVICES")==""
    if sglang and kind!="gdn":raise ValueError("The separate accelerated cohort belongs to GDN")
    base=ROOT/"run"/("gdn_sglang" if sglang else kind)
    if kind=="gdn":
        sys.path.insert(0,str(ARCH/"source"))
        import common
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(str(QMODEL if kind=="gdn" else KMODEL),local_files_only=True,
                                            trust_remote_code=kind=="kda")
    data=LING_HISTORY/"manifests/aime26_frozen_source.jsonl";script=LING_HISTORY/"aime26_scorer_v4.py"
    assert digest(data)=="0a744825990f027c6c4455b78776512964bfdbde1e39e8826ad188c6a0d74b9d"
    assert digest(script)=="fa5dd904c7d1887df4b8c23613f37b8d438ea494cb72607b89be8e07d55a343b"
    spec=importlib.util.spec_from_file_location("gdn_kda_frozen_v4",script)
    scorer=importlib.util.module_from_spec(spec);sys.modules[spec.name]=scorer;spec.loader.exec_module(scorer)
    rows={r["problem_id"]:r for r in map(json.loads,data.read_text().splitlines())}
    assert len(rows)==30
    stamp=digest(base/"endpoint_protocol.json")
    count=0
    seals=[only] if only else sorted((base/"endpoints/formal").glob("*/*/*/validated.json"))
    codesha=digest(script)
    goldsha=digest(data)
    for seal_file in seals:
        dr=seal_file.parent;cert=read(seal_file);f=dr/"result.json"
        assert cert["sha256"]==digest(f) and cert["protocol_sha256"]==stamp
        dest=dr/"score.json"
        if dest.exists():
            old=read(dest)
            assert old["result_sha256"]==cert["sha256"] and old["scorer_sha256"]==codesha and old["gold_sha256"]==goldsha
            count+=1
            continue
        r=read(f);assert r["scope"]=="formal" and r["seed"]==cert["seed"]
        txt=tokenizer.decode(r["output_ids"],skip_special_tokens=True)
        assert txt==r["raw_text"] and ints_sha(r["output_ids"])==r["token_sha256_int64le"]
        gold=rows[cert["sample"]]
        finish=("length" if r["end"]=="length" else "stop") if kind=="kda" else r["end"]
        result=scorer.extract_v4(txt,termination_reason=finish,problem_text=gold["problem"])
        right=bool(scorer.compare_with_gold(result,gold["answer"]))
        vals=dict(model=kind,method=r["method"],question_id=cert["sample"],seed=r["seed"],scope="formal",
            result_sha256=cert["sha256"],scorer_sha256=digest(script),gold_sha256=digest(data),input_sha256=r["prompt_sha256_int64le"],
            raw_token_sha256=r["token_sha256_int64le"],tokens=len(r["output_ids"]),finish=r["end"],cap=r["cap"],
            truncated=r["end"]=="length",answer=result.normalized_value,reference_answer=gold["answer"],
            abstained=result.status=="ABSTAIN",correct=right)
        dest=dr/"score.json"
        if dest.exists():assert vals==read(dest)
        else:save_json(dest,vals)
        count+=1
    print(kind,"scored fully terminated endpoints",count,flush=True)

if __name__=="__main__":
    from pathlib import Path
    p=argparse.ArgumentParser();p.add_argument("kind",choices=("kda","gdn"));p.add_argument("--record",type=Path)
    p.add_argument("--sglang",action="store_true")
    args=p.parse_args();score(args.kind,args.record,args.sglang)
