"""Bind seven-proposal observables to authenticated, paired execution records."""

from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np

from policies import History
from hibana_feedback import HibanaFeedback
from prepare import DEPTHS, file_hash, read


def output_evidence(row):
    bins=[[r for r in row["rounds"] if r["k"]==k] for k in DEPTHS]
    assert all(len(v)==3 for v in bins)
    choices=[q[0] for q in bins]
    stable=all(len({(tuple(x["candidates"]),tuple(x["raw_output"]),tuple(x["reference_raw_output"]))
                    for x in rs})==1 for rs in bins)
    nested=all(a["candidates"]==b["candidates"][:len(a["candidates"])] for a,b in zip(choices,choices[1:]))
    paired=all(x["raw_output"]==x["reference_raw_output"] for rs in bins for x in rs)
    clipped=any(x["stop"] is not None or x["reference_stop"] is not None for rs in bins for x in rs)
    n=np.array([[len(x["output"]) for x in rs] for rs in bins],np.int16)
    a=np.array([[x["accepted"] for x in rs] for rs in bins],np.int16)
    t=np.array([[x["wall_ns"]*1e-9 for x in rs] for rs in bins],np.float64)
    boundary=row["distance_to_archived_stop"]<16 or row["region"].startswith(("edge","outside"))
    failures=dict(nonnested=not nested,unstable=not stable,reference_disagreement=not paired,
                  nonmonotonic=bool(np.any(np.diff(n,axis=0)<0)),eos_branch=clipped,boundary=boundary)
    wide=choices[-1]
    survival=wide["accepted"]>=np.arange(1,8)
    extra=np.diff(n[:,0])>0
    if not any(failures.values()):
        assert np.array_equal(extra,survival[3:])
        assert np.all(n==a+1) and np.all(t>0)
    return n,a,t,survival,extra,wide["candidates"],failures


def prerequest(prompt_tokens,position,history):
    statistics=history.features()
    return np.array([np.log1p(prompt_tokens),np.log1p(position),np.log1p(prompt_tokens+position),
                     np.log1p(history.total),history.q,*statistics],dtype=np.float32)


class Data:
    def __init__(self,run,old_reader,old_dense,include_test,*,allow_partial=False):
        self.meta=[]
        self.audit=[]
        self.prompts={}
        columns={}
        stage_names=("revisit","test") if include_test else ("revisit",)
        for stage in stage_names:
            root=run/"results"/stage
            if not allow_partial:
                assert read(root/"complete.json")["passed"]
            for prompt in read(root/"plan.json")["prompts"]:
                key=prompt["key"]
                seal=root/"receipts"/f"{key}.json"
                if allow_partial and not seal.is_file():
                    continue
                assert key not in self.prompts
                self.prompts[key]=prompt
                receipt=read(seal)
                assert receipt["passed"] and receipt["input_sha256"]==prompt["input_sha256"]
                if not receipt["prefixes"]:
                    continue
                fn=root/"features"/f"{key}.npz"
                hist=root/"history"/f"{key}.json"
                assert receipt["feature_sha256"]==file_hash(fn) and receipt["history_sha256"]==file_hash(hist)
                if prompt["archived"]:
                    old=prompt["old_branch"]
                    raw=old_dense/old.removeprefix("archive/") if old.startswith("archive/") else old_reader/old
                    assert file_hash(raw)==prompt["old_branch_sha256"]==receipt.get("old_branch_sha256",prompt["old_branch_sha256"])
                else:
                    raw=root/"branches"/f"{key}.json"
                    assert file_hash(raw)==receipt["branches_sha256"]
                by_position={b["position"]:b for b in read(raw)}
                stream=read(hist)
                current=History()
                feedback=HibanaFeedback()
                cursor=0
                with np.load(fn,allow_pickle=False) as arrays:
                    s={n:arrays[n] for n in arrays.files}
                for i,pos in enumerate(s["position"].tolist()):
                    row=by_position[pos]
                    while stream[cursor]["position"]<pos:
                        x=stream[cursor]
                        assert x["position"]+x["committed"]<=pos
                        current.observe(3,x["accepted"],x["committed"])
                        feedback.observe(3,x["accepted"])
                        cursor+=1
                    assert stream[cursor]["position"]==pos
                    n,a,t,y,extra,winner,reasons=output_evidence(row)
                    mismatch=s["candidates"][i].tolist()!=winner
                    assert mismatch==bool(not s["archived_candidate_match"][i])
                    reasons["probe_candidate_mismatch"]=mismatch
                    ident=dict(key=key,position=pos,prefix=row["prefix_sha256"],prompt_id=prompt["prompt_id"],
                        input_hash=prompt["input_sha256"],role=prompt["role"],group=prompt["group"],
                        archive=prompt["archived"],distance_to_stop=row["distance_to_archived_stop"],
                        y4=int(extra[0]),y5=int(extra[1]),y6=int(extra[2]),y7=int(extra[3]),
                        accepted=int(y.sum()),**reasons)
                    self.audit.append(ident)
                    if any(reasons.values()):
                        continue
                    self.meta.append(ident)
                    d=dict(x=prerequest(prompt["prompt_tokens"],pos,current),q=feedback.q,runtime=row["physical_ring"],
                           n=n,a=a,t=t,y=y,extra=extra,proposal=s["candidates"][i],s=s["metrics"][i],
                           hidden=s["mtp_hidden"][i])
                    for name,v in d.items():
                        columns.setdefault(name,[]).append(v)
        self.c={k:np.asarray(v) for k,v in columns.items()}
        self.key=np.asarray([m["key"] for m in self.meta])
        self.group=np.asarray([m["group"] for m in self.meta])
        self.role=np.asarray([m["role"] for m in self.meta])
        self.hash=np.asarray([m["prefix"] for m in self.meta])
        assert len(set(self.hash))==len(self.hash)>0

    def folds(self):
        dev=self.role=="development"
        assignment=np.full(len(self.key),-1)
        for g in ("speed8","speed32"):
            ids=sorted(set(self.key[dev&(self.group==g)]),
                       key=lambda x:sha256(("gdn-reader-group-fold-v1:"+x).encode()).digest())
            for i,key in enumerate(ids):
                assignment[self.key==key]=i%4
        for k in range(4):
            yield k,dev&(assignment!=k),dev&(assignment==k)

    def inventory(self):
        records=[]
        for g in ("speed8","speed32"):
            for r in sorted(set(self.role)):
                rows=[a for a in self.audit if a["group"]==g and a["role"]==r]
                take=(self.group==g)&(self.role==r)
                bad=Counter(field for a in rows for field in ("unstable","nonnested","reference_disagreement",
                    "nonmonotonic","boundary","eos_branch","probe_candidate_mismatch") if a[field])
                records.append(dict(group=g,role=r,prompts=sum(p["group"]==g and p["role"]==r for p in self.prompts.values()),
                    usable_prompts=len(set(self.key[take])),collected=len(rows),usable=int(take.sum()),excluded=dict(bad)))
        return records
