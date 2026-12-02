"""Cross-check the recorded paired experiments using only standard-library CPU operations."""
import argparse
from array import array
from collections import Counter
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from statistics import median
import sys
from select_trials import long_prefix_for


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def ids_digest(ids):
    values = array("q", ids)
    if sys.byteorder != "little":
        values.byteswap()
    return sha256(values.tobytes()).hexdigest()


def check_timing(data, rounds):
    expected = ["reference", "candidate", "candidate", "reference"] * (rounds // 2)
    records = data["runs"]
    assert [r["engine"] for r in records] == expected
    pairs = []
    equal_logits = equal_sample = True
    for i in range(rounds):
        pair = {r["engine"]: r for r in records if r["pair"] == i}
        ref, new = pair["reference"], pair["candidate"]
        for r in (ref, new):
            assert r["steps"] == (64 if data["prefix"] == 4096 else 96)
            seconds = r["seconds"] if "seconds" in r else r["wall_seconds"]
            assert isclose(r["steps"]/seconds, r["tokens_per_second"])
        pairs.append(new["tokens_per_second"]/ref["tokens_per_second"])
        equal_logits &= ref["final_logits"] == new["final_logits"]
        equal_sample &= ref["sampled"] == new["sampled"]
    assert equal_logits == data["final_logits_same"] and equal_sample == data["sampled_same"]
    assert pairs == data["paired_speedup"] and isclose(median(pairs), data["median_paired"])


def check_trace(path, model_layers):
    data = read(path)
    ref_path = path.with_name("reference.json")
    assert digest(ref_path) == data["reference_sha256"]
    baseline = read(ref_path)
    new, ref = data["rows"], baseline["rows"]
    fixed = baseline["forced_steps"] + 1
    assert len(ref) == len(new) == fixed + 16
    fields = {str(i) + "/" + k for i in model_layers for k in ("codes", "high", "scale")}
    assert all(set(r["state"]) == fields and r["step"] == i for group in (ref,new) for i,r in enumerate(group))
    stats = data["compare"]
    assert all(sum(a[k] != b[k] for a,b in zip(ref[:fixed],new[:fixed])) == stats[label]
               for k,label in (("state","state_differences"),("logits","logits_differences"),
                               ("top1","top1_differences"),("sampled","sampled_differences")))
    assert (ref == new) == stats["exact_all_positions"]
    return ref == new


def check_answer(directory, kind, root):
    data = read(directory/"comparison.json")
    case = read(directory/"case.json")
    ids = []
    e = (root/"run/gdn_sglang" if kind=="gdn" else root/"cohorts/kda_176k/run/kda")
    for variant in ("reference","candidate"):
        path = directory/(variant+".json")
        raw, score = read(path), read(path.with_suffix(".score.json"))
        assert raw["question"] == score["question"] == case["id"]
        assert raw["end"] in ("eos","length") and raw["cap"] == case["cap"]
        assert score["result_sha256"] == digest(path) and raw["ids_sha256"] == ids_digest(raw["tokens"])
        assert score["tokens"] == len(raw["tokens"]) and data[variant] == score
        assert score["scorer_sha256"] == "fa5dd904c7d1887df4b8c23613f37b8d438ea494cb72607b89be8e07d55a343b"
        assert score["gold_sha256"] == "0a744825990f027c6c4455b78776512964bfdbde1e39e8826ad188c6a0d74b9d"
        assert raw["seed"] == data["seed"] == case["seed"] == 1
        ids.append(raw["tokens"])
    ref, new = ids
    first = next((i for i,(a,b) in enumerate(zip(ref,new)) if a!=b),None)
    if first is None and len(ref)!=len(new):
        first=min(len(ref),len(new))
    assert first == data["first_different_token"] and (ref==new) == data["same_tokens"]
    history=e/"endpoints/formal"/case["id"]/"1"/raw["label"]/"result.json"
    assert digest(history)==case["historical_sha256"] and read(history)["output_ids"] == ref
    assert data["reference_matches_historical"]
    return data["same_tokens"]


def main(path):
    project=Path(__file__).resolve().parents[1]
    stats=Counter()
    for model in ("gdn","kda"):
        base=path/model
        runtime=read(base/"answer_runtime.json")
        assert runtime["uuid"].lower().replace("gpu-","")=="ea000002-0000-4000-8000-000000000002"
        assert runtime["gpu"]=="NVIDIA GeForce RTX 4090"
        assert read(path/"cpu_fixture"/model/"parity.json")["match"]
        selection=read(base/"selection.json")
        long_prefix=long_prefix_for(path,model)
        for short in sorted((base/"speed_4096").glob("*.json")):
            feature,label=short.stem.split("__")
            data=read(short)
            check_timing(data,4); stats["short_ab_pairs"]+=4
            documents=sorted((base/"replay").glob("*/"+label+"/"+feature+".json"))
            assert len(documents)==2
            stats["treatments"]+=1
            for doc in documents:
                stats["replay_documents"]+=1
                stats["exact_documents"]+=check_trace(doc,runtime["layers"])
        for pair in selection["long"]:
            data=read(base/("speed_"+str(long_prefix))/(pair.replace("/","__")+".json"))
            assert data["prefix"]==data["prefill_chunk_size"]==long_prefix
            check_timing(data,2); stats["long_ab_pairs"]+=2
        for pair in selection["answers"]:
            stats["identical_answer_pairs"]+=check_answer(base/"answers"/pair.replace("/","__"),model,project)
            stats["complete_answer_pairs"]+=1
    out=path/"evidence_checks.json"
    out.write_text(json.dumps(dict(stats),sort_keys=True,indent=2)+"\n")
    print(out.read_text())


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("run_directory", type=Path)
    main(parser.parse_args().run_directory)
