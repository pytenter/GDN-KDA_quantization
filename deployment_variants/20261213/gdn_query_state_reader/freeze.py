"""Bind the archived prompts and independently pre-register SPEED-Bench additions."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np

from plan import write
from prepare import CAP, DATASETS, file_hash, ids_hash, read


def split(root, previous, corpus):
    from pyarrow.parquet import read_table
    from transformers import AutoTokenizer

    original=previous/"results/dense"
    plan=read(previous/"plan-dense.json")
    assert (previous/"ops/dense.exit").read_text().strip()=="0"
    assert read(original/"complete.json")["prefixes"]==2516
    assert len(plan["prompts"])==40 and plan["repeats"]==3
    sets={g:read(root/"inputs"/f"{g}.json") for g in DATASETS}
    old_inputs=read(previous/"holdout-inputs.json")["cases"]
    used={c["id"] for s in sets.values() for c in s["cases"]+s["warm"]}
    used.update(c["id"] for c in old_inputs.values())
    texts={c["text_sha256"] for s in sets.values() for c in s["cases"]+s["warm"]}
    texts.update(c["text_sha256"] for c in old_inputs.values())
    assert all(file_hash(root/"inputs"/f"{g}.json")==plan["input_files"][g] for g in DATASETS)
    assert len({p["prompt_id"] for p in plan["prompts"]})==40
    for p in plan["prompts"]:
        p["archived"]=True
        if p["role"]=="holdout":
            p["role"]="historical"

    args=plan["archived_manifest"]["argv"]
    capacity=int(args[args.index("--context-length")+1])
    maximum=min(capacity-CAP-9,max(p["prompt_tokens"] for p in plan["prompts"]))
    tokenizer=AutoTokenizer.from_pretrained(root/"models/Qwen3.5-9B",local_files_only=True)
    additions,inputs,counts=[],{},{}
    files={"speed8":corpus/"inputs/throughput_8k.parquet",
           "speed32":corpus/"historical-32k/inputs/throughput_32k.parquet"}
    for g in DATASETS:
        path=files[g]
        assert file_hash(path)==sets[g]["parquet_sha256"]
        rows=read_table(path,columns=["question_id","turns","category"]).to_pylist()
        distinct=[]
        low,high=(7168,10240) if g=="speed8" else (30000,maximum)
        assert low<=high
        ordered=sorted(rows,key=lambda c:sha256(("gdn-query-reader-split-v1:"+c["question_id"]).encode()).digest())
        eligible=0
        for row in ordered:
            if row["category"]!="low_entropy" or len(row["turns"])!=1:
                continue
            eligible+=1
            identifier=row["question_id"]
            if identifier in used:
                continue
            text=row["turns"][0]
            digest=sha256(text.encode()).hexdigest()
            if digest in texts:
                continue
            chat=tokenizer.apply_chat_template([{"role":"user","content":text}],tokenize=False,
                                               add_generation_prompt=True,enable_thinking=False)
            ids=tokenizer(chat,add_special_tokens=False).input_ids
            if not low<=len(ids)<=high:
                continue
            distinct.append((identifier,digest,ids))
            used.add(identifier)
            texts.add(digest)
        ntest=min(16,max(1,len(distinct)//4)) if distinct else 0
        ndev=min(48,len(distinct)-ntest)
        counts[g]=dict(parquet_rows=len(rows),eligible_before_identity_and_length=eligible,
                       new_feasible=len(distinct),new_development=ndev,new_test=ntest,
                       window=[low,high],parquet_sha256=file_hash(path))
        for i,(identifier,digest,ids) in enumerate(distinct[:ntest+ndev]):
            role="test" if i<ntest else "development"
            key=f"reader-new-{g}-{i:03d}"
            h=ids_hash(ids)
            additions.append(dict(
                key=key,group=g,index=i,prompt_id=identifier,prompt_tokens=len(ids),
                input_sha256=h,text_sha256=digest,role=role,archived=False,samples=[],
            ))
            inputs[key]=dict(id=identifier,input_ids=ids,input_sha256=h,text_sha256=digest)
    duplicate_check=[p["prompt_id"] for p in plan["prompts"]+additions]
    assert len(duplicate_check)==len(set(duplicate_check))
    write(root/"added-inputs.json",inputs)
    write(root/"original-plan.json",plan)
    for role in ("development","test"):
        write(root/f"added-{role}.json",dict(
             **{k:v for k,v in plan.items() if k!="prompts"},
             prompts=[p for p in additions if p["role"]==role]))
    write(root/"splits.json",dict(data_revision=plan["data_revision"],counts=counts,
          old_plan_sha256=file_hash(previous/"plan-dense.json"),
          added_inputs_sha256=file_hash(root/"added-inputs.json"),
          identities=[{k:p[k] for k in ("key","group","role","input_sha256","prompt_id","archived")}
                      for p in plan["prompts"]+additions]))
    rng=np.random.default_rng(44201)
    basis={}
    for key in ("key","value"):
        q,r=np.linalg.qr(rng.standard_normal((128,32)))
        basis[key]=(q*np.sign(np.diag(r))).astype(np.float32)
    np.savez(root/"basis.npz",**basis)
    print("FROZEN",counts,Counter((p["group"],p["role"]) for p in plan["prompts"]+additions),flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("previous",type=Path)
    p.add_argument("corpus",type=Path)
    a=p.parse_args()
    split(a.root,a.previous,a.corpus)
