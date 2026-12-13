"""Freeze exact previous traces, and hold out new, source-disjoint SPEED-Bench prompts."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from pathlib import Path

from plan import write
from prepare import CAP, DATASETS, file_hash, ids_hash, read


def previous_data(previous,root):
    existing={g:read(root/"inputs"/f"{g}.json") for g in DATASETS}
    inputs=read(previous/"added-inputs.json")
    inputs.update(read(previous/"archive/holdout-inputs.json")["cases"])
    ids,content=set(),set()
    for data in existing.values():
        for p in data["cases"]+data["warm"]:
            ids.add(p["id"])
            content.add(p["text_sha256"])
    ids.update(p["id"] for p in inputs.values())
    content.update(p["text_sha256"] for p in inputs.values())
    prompts=[]
    for split in ("archived","development","test"):
        stage=previous/"results"/split
        assert read(stage/"complete.json")["passed"]
        assert (previous/"ops"/f"{split}.exit").read_text().strip()=="0"
        for row in read(stage/"plan.json")["prompts"]:
            key=row["key"]
            receipt_path=stage/"receipts"/f"{key}.json"
            receipt=read(receipt_path)
            if key not in inputs:
                inputs[key]=existing[row["group"]]["cases"][row["index"]]
            source=inputs[key]
            assert source["id"]==row["prompt_id"] and ids_hash(source["input_ids"])==row["input_sha256"]
            assert receipt["passed"] and receipt["prefixes"]>0
            history=stage/"history"/f"{key}.json"
            assert file_hash(history)==receipt["history_sha256"]
            if split=="archived":
                original=previous/"archive/results/dense"
                branches=original/"prefixes"/f"{key}.json"
                digest=read(original/"receipts"/f"{key}.json")["prefix_sha256"]
            else:
                branches=stage/"branches"/f"{key}.json"
                digest=receipt["branches_sha256"]
            assert file_hash(branches)==digest
            branches_path=str(branches.relative_to(previous))
            raw=read(branches)
            # In every reused record, the processed prefix precedes the current candidate chain.
            samples=[{name:t[name] for name in ("position","region","prefix_sha256","anchor",
                        "distance_to_archived_stop")} for t in raw]
            assert len(samples)==receipt["prefixes"]
            assert len(receipt["output_ids"])==receipt["output_tokens"]
            assert ids_hash(receipt["output_ids"])==receipt["output_sha256"]
            state=dict(**row)
            state.update(archived=True,samples=samples,source_split=split,
                  role="recall" if row["role"]=="test" else row["role"],
                  archived_output_tokens=receipt["output_tokens"],archived_output_sha256=receipt["output_sha256"],
                  archived_finish=receipt["stop"]["type"],old_history_sha256=receipt["history_sha256"],
                  old_branch=branches_path,old_branch_sha256=digest,old_receipt_sha256=file_hash(receipt_path))
            prompts.append(state)
    assert Counter((p["group"],p["role"]) for p in prompts)==Counter(
        {(g,s):n for g in DATASETS for s,n in (("development",64),("historical",4),("recall",16))})
    return prompts,inputs,ids,content,existing


def freeze(root,previous,official,n):
    from pyarrow.parquet import read_table
    from transformers import AutoTokenizer
    assert read(root/"evidence/reader-checks.json")["passed"]
    prev,inputs,used,texts,existing=previous_data(previous,root)
    protocol=read(previous/"original-plan.json")
    archive=protocol["archived_manifest"]
    args=archive["argv"]
    ctx=int(args[args.index("--context-length")+1])
    model=root/"models/Qwen3.5-9B"
    tokenizer=AutoTokenizer.from_pretrained(model,local_files_only=True)
    prior_counts=read(previous/"splits.json")["counts"]
    new,counts=[],{}
    for g,rel in (
        ("speed8","inputs/throughput_8k.parquet"),
        ("speed32","historical-32k/inputs/throughput_32k.parquet"),
    ):
        path=official/rel
        digest=file_hash(path)
        assert digest==prior_counts[g]["parquet_sha256"]==existing[g]["parquet_sha256"]
        data=read_table(path,columns=["question_id","turns","category"]).to_pylist()
        ordered=sorted(data,key=lambda p:sha256(("early-mtp-independent-v1:"+p["question_id"]).encode()).digest())
        low,high=prior_counts[g]["window"]
        eligible=0
        extra=[]
        for p in ordered:
            if p["category"]!="low_entropy" or len(p["turns"])!=1:
                continue
            eligible+=1
            identity=p["question_id"]
            text=p["turns"][0]
            content=sha256(text.encode()).hexdigest()
            if identity in used or content in texts:
                continue
            rendered=tokenizer.apply_chat_template([{"role":"user","content":text}],tokenize=False,
                                                   add_generation_prompt=True,enable_thinking=False)
            tok=tokenizer(rendered,add_special_tokens=False).input_ids
            if not low<=len(tok)<=min(high,ctx-CAP-9):
                continue
            extra.append((identity,text,rendered,content,tok))
            used.add(identity)
            texts.add(content)
        for i,(identity,text,rendered,content,tok) in enumerate(extra[:n]):
            key=f"early-new-{g}-{i:03d}"
            input_hash=ids_hash(tok)
            inputs[key]=dict(id=identity,input_ids=tok,input_sha256=input_hash,text_sha256=content,
                rendered=rendered,rendered_sha256=sha256(rendered.encode()).hexdigest())
            new.append(dict(key=key,group=g,index=i,prompt_id=identity,prompt_tokens=len(tok),input_sha256=input_hash,
                text_sha256=content,rendered_sha256=inputs[key]["rendered_sha256"],role="test",
                archived=False,samples=[],online_priority=(i<32)))
        counts[g]=dict(rows=len(data),eligible=eligible,available_after_filters=len(extra),selected=min(n,len(extra)),
            online_priority=min(32,n,len(extra)),token_window=[low,high],source_sha256=digest)
    assert len({p["prompt_id"] for p in prev+new})==len(prev)+len(new)
    kwargs=dict(revision=protocol["data_revision"],archived_manifest=archive,previous_manifest_sha256=file_hash(
        root/"evidence/reader-sha256.json"),greedy=True,cap=CAP,seed=1,reply_slots=16)
    write(root/"revisit.json",dict(**kwargs,prompts=prev))
    write(root/"new-test.json",dict(**kwargs,prompts=new))
    write(root/"input-tokens.json",inputs)
    write(root/"split.json",dict(**kwargs,counts=counts,roles=dict(Counter(p["role"] for p in prev+new)),
        inputs_sha256=file_hash(root/"input-tokens.json"),archive_sha256=file_hash(root/"revisit.json"),
        test_sha256=file_hash(root/"new-test.json"),
        online_primary="first 32 in frozen hash order per length, followed by remaining independent prompts"))
    print("EARLY_MTP_SPLITS",counts,Counter((r["group"],r["role"]) for r in prev+new),flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("previous",type=Path)
    p.add_argument("official",type=Path)
    p.add_argument("--new-per-length",type=int,default=64)
    a=p.parse_args()
    freeze(a.root,a.previous,a.official,a.new_per_length)
