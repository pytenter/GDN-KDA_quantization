"""Freeze additional held-out prompts and densify real k=3 round boundaries."""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

from prepare import CAP, DATASETS, file_hash, ids_hash, read


def write(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, separators=(",",":"), allow_nan=False)+"\n")
    temporary.replace(path)


def initialize(root, old, data_root):
    from pyarrow.parquet import read_table
    from transformers import AutoTokenizer

    plan = read(old/"plan.json")
    assert read(old/"ops/final-verification.json")["passed"]
    for p in plan["prompts"]:
        p["role"] = "development"
    groups = {d:read(root/"inputs"/f"{d}.json") for d in DATASETS}
    known = [c for f in groups.values() for c in f["cases"]+f["warm"]]
    ids = {c["id"] for c in known}
    texts = {c["text_sha256"] for c in known}
    maximum = max(c["prompt_tokens"] for c in known)
    heldout = dict(revision=plan["data_revision"], cases={})
    rows = []
    tokenizer = AutoTokenizer.from_pretrained(root/"models/Qwen3.5-9B",local_files_only=True)
    for d,path in (
        ("speed8",data_root/"inputs/throughput_8k.parquet"),
        ("speed32",data_root/"historical-32k/inputs/throughput_32k.parquet"),
    ):
        assert file_hash(path) == groups[d]["parquet_sha256"]
        candidates = read_table(path,columns=["question_id","turns","category"]).to_pylist()
        candidates.sort(key=lambda r:sha256(("gdn-state-aware-holdout-v1:"+r["question_id"]).encode()).digest())
        low = 7168 if d=="speed8" else 30000
        high = 10240 if d=="speed8" else maximum
        for case in candidates:
            identifier = case["question_id"]
            if identifier in ids or case["category"]!="low_entropy" or len(case["turns"])!=1:
                continue
            text = case["turns"][0]
            digest = sha256(text.encode()).hexdigest()
            if digest in texts:
                continue
            prompt = tokenizer.apply_chat_template([{"role":"user","content":text}],
                add_generation_prompt=True,enable_thinking=False,tokenize=False)
            tokens = tokenizer(prompt,add_special_tokens=False).input_ids
            if not low <= len(tokens) <= high:
                continue
            idx = sum(r["group"]==d for r in rows)
            key = f"holdout-{d}-{idx}"
            heldout["cases"][key] = dict(id=identifier,input_ids=tokens,input_sha256_uint32le=ids_hash(tokens),
                                         prompt_tokens=len(tokens),text_sha256=digest)
            rows.append(dict(key=key,group=d,index=idx,prompt_id=identifier,prompt_tokens=len(tokens),
                             input_sha256=ids_hash(tokens),samples=[],role="holdout"))
            ids.add(identifier)
            texts.add(digest)
            if idx == 3:
                break
        assert sum(r["group"]==d for r in rows)==4
    write(root/"holdout-inputs.json",heldout)
    write(root/"plan-original.json",plan)
    write(root/"plan-discover.json",dict(**{k:v for k,v in plan.items() if k!="prompts"},prompts=rows))


def previous_traces(depth):
    old = depth/"results/timing-k3"
    rows = {r["rid"]:r for r in read(old/"requests.json") if r["mode"]=="timing" and r["repeat"]==0}
    bounds = defaultdict(list)
    with (old/"rounds.jsonl").open() as stream:
        for line in stream:
            frame = json.loads(line)
            rid, = frame["ids"]
            if frame["mode"]=="DECODE" and rid in rows and frame["before"][rid] < min(
                    frame["after"][rid],rows[rid]["output_tokens"]):
                bounds[rid].append(frame["before"][rid])
    return rows,bounds


def choose_positions(candidates, original, n=64):
    selected = set(original)
    assert selected <= set(candidates)
    unused = set(candidates)-selected
    while unused and len(selected)<n:
        # Greedy spacing on output position, with stable tie-breaking.
        if not selected:
            point = candidates[len(candidates)//2]
        else:
            point = max(unused,key=lambda x:(min(abs(x-y) for y in selected),-x))
        selected.add(point)
        unused.remove(point)
    return sorted(selected)


def dense(root, depth):
    plan = read(root/"plan-original.json")
    archive,bounds = previous_traces(depth)
    holdout = read(root/"plan-discover.json")["prompts"]
    data = {d:read(root/"inputs"/f"{d}.json") for d in DATASETS}
    unseen = read(root/"holdout-inputs.json")["cases"]
    discover = root/"results/discover"
    assert read(discover/"complete.json")["passed"]
    for prompt in plan["prompts"]+holdout:
        samples = prompt["samples"]
        if prompt["role"] == "development":
            row = archive[prompt["archived_id"]]
            positions = bounds[prompt["archived_id"]]
            tokens = row["output_ids"]
            ids = data[prompt["group"]]["cases"][prompt["index"]]["input_ids"]
        else:
            row = read(discover/"receipts"/f"{prompt['key']}.json")
            trace = read(discover/"history"/f"{prompt['key']}.json")
            tokens = row["output_ids"]
            positions = [x["position"] for x in trace if x["position"]<len(tokens)]
            ids = unseen[prompt["key"]]["input_ids"]
            prompt.update(archived_output_tokens=len(tokens),archived_output_sha256=ids_hash(tokens),
                          archived_finish=row["stop"]["type"],archived_id=prompt["key"])
        assert ids_hash(ids)==prompt["input_sha256"] and ids_hash(tokens)==prompt["archived_output_sha256"]
        interior = sorted({x for x in positions if x>=4 and len(tokens)-x>=16})
        frozen = {x["position"]:x for x in samples}
        original = [x["position"] for x in samples if not x["region"].startswith("edge")]
        picks = choose_positions(interior,original)
        if not samples:
            edge = [x for x in positions if 0 < len(tokens)-x < 16]
            if edge:
                e = min(edge,key=lambda p:(abs(len(tokens)-p-4),p))
                picks.append(e)
        else:
            picks.extend(x for x in frozen if x not in picks)
        rows = []
        for position in sorted(set(picks)):
            gap = len(tokens)-position
            fraction = position/len(tokens)
            end = "edge_eos" if prompt["archived_finish"]=="stop" else "edge_cap"
            region = end if gap<16 else ("early" if fraction<1/3 else ("middle" if fraction<2/3 else "late"))
            row = frozen.get(position,dict(position=position,region=region,distance_to_archived_stop=gap,
                prefix_sha256=ids_hash(ids+tokens[:position]),anchor=tokens[position-1],cap_remaining=CAP-position))
            rows.append(dict(**row,original_sample=position in frozen))
        prompt["samples"] = rows
        prompt["available_interior"] = len(interior)
    plan["prompts"].extend(holdout)
    write(root/"plan-dense.json",plan)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--previous",type=Path)
    p.add_argument("--data-root",type=Path)
    p.add_argument("--depth",type=Path)
    a=p.parse_args()
    if a.depth:
        dense(a.root,a.depth)
    else:
        initialize(a.root,a.previous,a.data_root)
