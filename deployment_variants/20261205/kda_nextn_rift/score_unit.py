"""Validate the stored token trajectory and score it with the frozen AIME scorer."""
import importlib.util
import json
import os
from pathlib import Path
import sys

from transformers import AutoTokenizer
from formal import ARM, BASE, CODE, METHOD, PROTOCOL, PROTOCOL_SHA, ROOT, digest_tokens
from study import digest, read, save_json


def persist(path, row):
    if path.is_file():
        assert read(path)==row,path
    else:
        save_json(path,row)


def score(dest):
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    payload=dest/"result.json"
    row=read(payload)
    q,seed=row["question"],row["seed"]
    assert seed in (1,2) and dest==ROOT/"endpoints"/ARM/q/str(seed)
    assert (row["scope"],row["method"],row["arm"])==("formal",METHOD,ARM)
    assert row["source_sha256"]==digest(CODE/"SHA256SUMS")
    assert row["protocol_sha256"]==digest(PROTOCOL)==PROTOCOL_SHA
    protocol=read(PROTOCOL)
    case=protocol["cases"][q]
    assert (row["prompt_sha256_int64le"],row["cap"])==(case["prompt_sha"],case["cap"])
    tokens=row["output_ids"]
    eos=protocol["sampler"]["EOS"]
    assert row["token_sha256_int64le"]==digest_tokens(tokens)
    assert 0<len(tokens)<=case["cap"] and row["engine_meta"]["spec_verify_ct"]>0
    assert (row["end"]=="eos" and eos not in tokens[:-1] and tokens[-1]==eos) or (
        row["end"]=="length" and eos not in tokens and len(tokens)==case["cap"])
    target=read(BASE/"ops/models-ready.json")["target"]
    text=AutoTokenizer.from_pretrained(target,local_files_only=True,trust_remote_code=True).decode(
        tokens,skip_special_tokens=True)
    assert text==row["raw_text"]
    ref=Path("/srv/recurrent-assets/worktrees/ling-sglang-dense-aime26-last20-256k-singleseed-v1/experiments/LING_SGLANG_DENSE_AIME26_LAST20_256K_SINGLESEED_V1")
    source=ref/"aime26_scorer_v4.py"
    gold=ref/"manifests/aime26_frozen_source.jsonl"
    scorer_sha="fa5dd904c7d1887df4b8c23613f37b8d438ea494cb72607b89be8e07d55a343b"
    gold_sha="0a744825990f027c6c4455b78776512964bfdbde1e39e8826ad188c6a0d74b9d"
    assert digest(source)==scorer_sha and digest(gold)==gold_sha
    spec=importlib.util.spec_from_file_location("frozen_v4",source)
    scorer=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=scorer
    spec.loader.exec_module(scorer)
    references={g["problem_id"]:g for g in map(json.loads,gold.read_text().splitlines())}
    extracted=scorer.extract_v4(text,termination_reason="length" if row["end"]=="length" else "stop",
                                problem_text=references[q]["problem"])
    binding=dict(method=METHOD,arm=ARM,gpu=row["gpu"],question=q,seed=seed,tokens=len(tokens),
                 end=row["end"],result_sha256=digest(payload),protocol_sha256=PROTOCOL_SHA)
    persist(dest/"validated.json",binding)
    persist(dest/"score.json",dict(**binding,correct=bool(scorer.compare_with_gold(extracted,references[q]["answer"])),
             answer=extracted.normalized_value,abstained=extracted.status=="ABSTAIN",
             scorer_sha256=scorer_sha,gold_sha256=gold_sha))


if __name__=="__main__":
    score(Path(sys.argv[1]))
