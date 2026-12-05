"""Seal one completed paired endpoint and score it in the original CPU tokenizer/scorer."""
import importlib.util
import os
from pathlib import Path
import sys

from transformers import AutoTokenizer
from endpoint_protocol import ints_sha
from prepare import ARM, NATIVE_256
from study import digest, read, save_json


def checked_write(path, record):
    if path.exists():
        assert read(path) == record, path
    else:
        save_json(path, record)


def main(dest):
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    root=Path(os.environ["LEAP_RUN"])
    slot=os.environ["LEAP_SLOT"]
    result=dest/"result.json"
    row=read(result)
    q,s=row["question"],row["seed"]
    assert dest == root/"slots"/slot/"endpoints"/q/str(s)
    assert [q,s] in read(root/"plan.json")["slots"][slot]
    assert row["method"]==ARM and row["scope"]=="formal" and row["protocol_sha256"]==NATIVE_256
    assert row["plan_sha256"]==digest(root/"plan.json")
    assert row["source_sha256"]==digest(Path(__file__).parent/"SHA256SUMS")
    p=root/"native_256k_protocol.json"
    assert digest(p)==NATIVE_256
    case=read(p)["cases"][q]
    tokens=row["output_ids"]
    assert row["prompt_sha256_int64le"]==case["prompt_sha"] and row["cap"]==case["cap"]
    assert ints_sha(tokens)==row["token_sha256_int64le"] and len(tokens)-1==row["graph_replays"]
    assert 0<len(tokens)<=row["cap"] and row["w16_flushes_per_layer"]==row["graph_replays"]//16
    assert (row["end"]=="eos" and tokens[-1]==156895 and 156895 not in tokens[:-1]) or (
        row["end"]=="length" and len(tokens)==row["cap"] and 156895 not in tokens)
    checked_write(dest/"validated.json", dict(method=ARM,sample=q,seed=s,token_count=len(tokens),
                  sha256=digest(result),protocol_sha256=NATIVE_256))
    target=read(Path(os.environ["LING_DEPLOY_ROOT"])/"ops/models-ready.json")["target"]
    text=AutoTokenizer.from_pretrained(target,local_files_only=True,trust_remote_code=True).decode(tokens,skip_special_tokens=True)
    assert text==row["raw_text"]
    ref=Path("/srv/recurrent-assets/worktrees/ling-sglang-dense-aime26-last20-256k-singleseed-v1/experiments/LING_SGLANG_DENSE_AIME26_LAST20_256K_SINGLESEED_V1")
    source=ref/"aime26_scorer_v4.py"
    gold=ref/"manifests/aime26_frozen_source.jsonl"
    assert digest(source)=="fa5dd904c7d1887df4b8c23613f37b8d438ea494cb72607b89be8e07d55a343b"
    assert digest(gold)=="0a744825990f027c6c4455b78776512964bfdbde1e39e8826ad188c6a0d74b9d"
    spec=importlib.util.spec_from_file_location("frozen_v4",source)
    scorer=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=scorer
    spec.loader.exec_module(scorer)
    import json
    refs={g["problem_id"]:g for g in map(json.loads,gold.read_text().splitlines())}
    parsed=scorer.extract_v4(text,termination_reason="length" if row["end"]=="length" else "stop",
                             problem_text=refs[q]["problem"])
    checked_write(dest/"score.json", dict(method=ARM,question=q,seed=s,tokens=len(tokens),end=row["end"],
        correct=bool(scorer.compare_with_gold(parsed,refs[q]["answer"])), answer=parsed.normalized_value,
        abstained=parsed.status=="ABSTAIN",result_sha256=digest(result),
        scorer_sha256=digest(source),gold_sha256=digest(gold)))


if __name__=="__main__":
    main(Path(sys.argv[1]))
