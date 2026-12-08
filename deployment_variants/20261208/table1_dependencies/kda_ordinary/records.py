"""Immutable campaign assignments and validated per-case scoring."""

import csv
from collections import Counter
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile

from archive import BASE, GOLD, NATIVE, PROTOCOL, SCORER, digest, hashes, load, verified_protocol

ROOT = Path(__file__).resolve().parents[1]
REF = Path("/srv/recurrent-assets/worktrees/ling-sglang-dense-aime26-last20-256k-singleseed-v1/experiments/LING_SGLANG_DENSE_AIME26_LAST20_256K_SINGLESEED_V1")
MODES = ("fp","r128","damp16","leap")


def utc():
    return datetime.now(timezone.utc).isoformat()


def save(path, row, immutable=False):
    blob = (json.dumps(row,ensure_ascii=False,allow_nan=False,sort_keys=True) + "\n").encode()
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as stream:
        stream.write(blob)
        stream.flush()
        os.fsync(stream.fileno())
        temp = Path(stream.name)
    try:
        if immutable:
            try:
                os.link(temp,path)
            except FileExistsError:
                assert path.read_bytes() == blob, path
        else:
            temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def plan(round_id, slot, mode=None):
    config = load(ROOT/"campaign.json")
    path = ROOT/f"round{round_id}.json"
    assert digest(path)==config["rounds"][str(round_id)] and config["protocol_sha256"]==PROTOCOL
    rows = load(path)[slot]
    counts=config["planned_per_slot"]
    assert round_id==1 and len(rows)==len(set(map(tuple,rows)))==sum(counts.values())
    assert Counter(m for m,_,_ in rows)==counts
    return [(m,q,s) for m,q,s in rows if mode is None or m==mode]


def location(round_id,slot,mode,q,seed):
    return ROOT/"endpoints"/f"round{round_id}"/slot/mode/q/str(seed)


def paused_r128(slot,round_id,mode,question,seed,protocol):
    if (round_id,mode)!=(1,"r128"):
        return None
    parent=load(ROOT/"campaign.json")["parent_r128"]
    path=ROOT/"archive"/f"parent-{slot}-r128.json"
    assert digest(path)==parent["snapshot_sha256"][slot]
    snapshot=load(path)
    assert snapshot["campaign_sha256"]==parent["campaign_sha256"]
    assert snapshot["slot"]==slot and snapshot["round"]==round_id
    candidate=[r for r in snapshot["scored"] if (r["question"],r["seed"])==(question,seed)]
    if not candidate:
        return None
    assert len(candidate)==1
    row=candidate[0]
    case=protocol["cases"][question]
    assert (row["config"],row["slot"],row["round"])==(mode,slot,round_id)
    assert row["protocol_sha256"]==PROTOCOL and type(row["correct"]) is bool
    assert row["prompt_sha256"]==case["prompt_sha"] and row["cap"]==case["cap"]
    old=Path(parent["root"])
    assert digest(old/"campaign.json")==parent["campaign_sha256"]
    source=old/"endpoints"/"round1"/slot/mode/question/str(seed)
    assert digest(source/"result.json")==row["result_sha256"]
    assert digest(source/"score.json")==row["score_sha256"]
    result=load(source/"result.json")
    assert result["gpu"]==load(ROOT/"campaign.json")["gpu"][slot]
    assert result["output_sha256"]==row["output_sha256"]
    assert result["campaign_sha256"]==parent["campaign_sha256"]
    manifest=Path(result["attempt"])/"manifest.json"
    assert digest(manifest)==result["manifest_sha256"]
    assert digest(manifest.with_name("qualified.json"))==result["qual_sha256"]
    assert load(manifest)["source"]["ordinary.py"]==digest(ROOT/"source"/"ordinary.py")
    return dict(row,origin="reused_paused_r128")


def validate(dest, slot, round_id, mode, q, seed, protocol, source=None):
    file = dest/"result.json"
    r = load(file)
    assert (r["slot"],r["round"],r["config"],r["question"],r["seed"])==(slot,round_id,mode,q,seed)
    assert r["protocol_sha256"]==PROTOCOL and r["campaign_sha256"]==digest(ROOT/"campaign.json")
    assert r["gpu"]==load(ROOT/"campaign.json")["gpu"][slot]
    if source is not None:
        assert r["config_source_sha256"]==source
    manifest = Path(r["attempt"])/"manifest.json"
    qualified = manifest.with_name("qualified.json")
    assert digest(manifest)==r["manifest_sha256"] and digest(qualified)==r["qual_sha256"]
    assert load(manifest)["config_source_sha256"]==r["config_source_sha256"]
    assert load(qualified)["passed"] and load(manifest)["gpu"]==r["gpu"]
    case,sampler = protocol["cases"][q],protocol["sampler"]
    tokens,eos,cap = r["output_ids"],sampler["EOS"],case["cap"]
    assert r["cap"]==cap and r["prompt_sha256"]==case["prompt_sha"] and 0<len(tokens)<=cap
    assert hashes(tokens)==r["output_sha256"] and eos not in tokens[:-1]
    assert r["end"]=="eos" and tokens[-1]==eos or r["end"]=="length" and tokens[-1]!=eos and len(tokens)==cap
    assert r["requested_seed"]==seed
    assert r["graph_replays"]==len(tokens)-1
    bound = dict(config=mode,question=q,seed=seed,slot=slot,round=round_id,cap=cap,
        prompt_sha256=case["prompt_sha"],output_sha256=r["output_sha256"],tokens=len(tokens),
        termination=r["end"],result_sha256=digest(file),origin="new",protocol_sha256=PROTOCOL)
    if (dest/"score.json").is_file():
        score = load(dest/"score.json")
        assert all(score[k]==v for k,v in bound.items())
        assert score["gold_sha256"]==GOLD and score["scorer_sha256"]==SCORER
        assert type(score["correct"]) is bool and load(dest/"validated.json")==bound
        return dict(score, score_sha256=digest(dest/"score.json"))
    return bound


def score_case(slot,round_id,mode,q,seed):
    assert os.environ.get("CUDA_VISIBLE_DEVICES")==""
    from transformers import AutoTokenizer
    assert (mode,q,seed) in plan(round_id,slot)
    protocol = verified_protocol()
    dest = location(round_id,slot,mode,q,seed)
    bound = validate(dest,slot,round_id,mode,q,seed,protocol)
    if "correct" in bound:
        return
    r=load(dest/"result.json")
    tok = AutoTokenizer.from_pretrained(load(BASE/"ops/models-ready.json")["target"],
        local_files_only=True,trust_remote_code=True)
    text = tok.decode(r["output_ids"],skip_special_tokens=True)
    assert text==r["raw_text"]
    scorer = REF/"aime26_scorer_v4.py"
    gold = REF/"manifests/aime26_frozen_source.jsonl"
    assert digest(scorer)==SCORER and digest(gold)==GOLD
    refs={r["problem_id"]:r for r in map(json.loads,gold.read_text().splitlines())}
    ref=refs[q]
    module = importlib.util.spec_from_file_location("frozen_v4",scorer)
    v4=importlib.util.module_from_spec(module)
    sys.modules[module.name]=v4
    module.loader.exec_module(v4)
    parsed=v4.extract_v4(text,termination_reason="length" if r["end"]=="length" else "stop",
                         problem_text=ref["problem"])
    save(dest/"validated.json",bound,immutable=True)
    save(dest/"score.json",dict(**bound,correct=bool(v4.compare_with_gold(parsed,ref["answer"])),
        abstained=parsed.status=="ABSTAIN",answer=parsed.normalized_value,
        scorer_sha256=SCORER,gold_sha256=GOLD),immutable=True)


def snapshot(slot,round_id):
    protocol=verified_protocol()
    complete,missing=[],[]
    for mode,q,seed in plan(round_id,slot):
        parent=paused_r128(slot,round_id,mode,q,seed,protocol)
        if parent is not None:
            assert not (location(round_id,slot,mode,q,seed)/"result.json").exists()
            complete.append(parent)
            continue
        dest=location(round_id,slot,mode,q,seed)
        if not (dest/"result.json").is_file():
            state="run_failure" if (dest/"failure.json").is_file() else "missing"
            missing.append(dict(config=mode,question=q,seed=seed,status=state))
            continue
        try:
            bound=validate(dest,slot,round_id,mode,q,seed,protocol)
            if "correct" in bound:
                bound.pop("answer",None)
                complete.append(bound)
            else:
                state="score_failure" if (dest/"failure.json").is_file() else "pending_score"
                missing.append(dict(config=mode,question=q,seed=seed,status=state))
        except (AssertionError,ValueError,OSError,KeyError,IndexError) as exc:
            missing.append(dict(config=mode,question=q,seed=seed,status="verification_failure",
                                reason=str(exc)[:300]))
    return dict(slot=slot,round=round_id,checked=utc(),campaign_sha256=digest(ROOT/"campaign.json"),
                scored=complete,missing=missing)


if __name__ == "__main__":
    action,slot,phase,*args=sys.argv[1:]
    if action=="score":
        mode,q,s=args
        score_case(slot,int(phase),mode,q,int(s))
    elif action=="snapshot":
        print(json.dumps(snapshot(slot,int(phase))))
    elif action=="seal":
        row=snapshot(slot,int(phase))
        print(len(row["scored"]),len(row["missing"]),flush=True)
        assert not row["missing"] and len(row["scored"])==len(plan(int(phase),slot))
        save(ROOT/f"round{phase}-{slot}-complete.json",row)
    else:
        raise ValueError(action)
