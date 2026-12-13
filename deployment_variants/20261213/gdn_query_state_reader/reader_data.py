"""Join archived measurements and new telemetry without loading all state banks."""

from collections import Counter
from hashlib import sha256
from pathlib import Path
import struct
from zipfile import ZipFile, ZIP_STORED

import numpy as np
from numpy.lib import format as npy

from prepare import DEPTHS, file_hash, read
from policies import History


def mapped_member(path,name):
    """Map an uncompressed NPY member and validate the ZIP local header."""
    with ZipFile(path) as archive:
        member=archive.getinfo(f"{name}.npy")
        assert member.compress_type==ZIP_STORED
    with path.open("rb") as stream:
        stream.seek(member.header_offset)
        header=stream.read(30)
        assert header[:4]==b"PK\x03\x04"
        names,extra=struct.unpack_from("<HH",header,26)
        stream.seek(names+extra,1)
        version=npy.read_magic(stream)
        shape,order,dtype={(1,0):npy.read_array_header_1_0,(2,0):npy.read_array_header_2_0}[version](stream)
        offset=stream.tell()
    assert not order and dtype==np.float32
    return np.memmap(path,mode="r",shape=shape,dtype=dtype,offset=offset)


def variant_labels(row):
    by_depth=[[q for q in row["rounds"] if q["k"]==k] for k in DEPTHS]
    assert all(len(rows)==3 for rows in by_depth)
    first=[rows[0] for rows in by_depth]
    stable=all(len({(tuple(q["candidates"]),tuple(q["raw_output"]),tuple(q["reference_raw_output"]))
                    for q in rows})==1 for rows in by_depth)
    nested=all(x["candidates"]==y["candidates"][:len(x["candidates"])]
               for x,y in zip(first,first[1:]))
    consistent=all(q["raw_output"]==q["reference_raw_output"] for rows in by_depth for q in rows)
    clipped=any(q["stop"] is not None or q["reference_stop"] is not None for rows in by_depth for q in rows)
    tokens=np.array([[len(q["output"]) for q in rows] for rows in by_depth])
    elapsed=np.array([[q["wall_ns"]/1e9 for q in rows] for rows in by_depth])
    accepted=np.array([[q["accepted"] for q in rows] for rows in by_depth])
    monotonic=bool(np.all(np.diff(tokens,axis=0)>=0))
    boundary=row["distance_to_archived_stop"]<16 or row["region"].startswith(("edge","outside"))
    issues=dict(unstable=not stable,nonnested=not nested,reference_disagreement=not consistent,
                nonmonotonic=not monotonic,eos_branch=clipped,boundary=boundary)
    reach=np.arange(1,8)
    survival=(first[-1]["accepted"]>=reach)
    extra=tokens[1:,0]>tokens[:-1,0]
    if not any(issues.values()):
        assert np.array_equal(extra,survival[3:])
    return issues,tokens,elapsed,accepted,survival,extra


def stats(exact,cheap):
    parts=[]
    for block in (exact,cheap):
        parts.extend((block.mean(-2),block.std(-2),block.max(-2)))
    return np.concatenate([x.reshape(-1) for x in parts])


class Corpus:
    """A bank stays mapped per request. Only requested heads and ranks are gathered."""

    def __init__(self,root,archive,stages,verify=True):
        self.root=root
        self.meta=[]
        self.audit=[]
        self.prompt_receipts={}
        self.shards=[]
        self.buffers={}
        self.masks=[]
        self._assemble(root,archive,stages,verify)

    def _assemble(self,root,archive,stages,verify):
        columns={}
        for stage in stages:
            results=root/"results"/stage
            assert read(results/"complete.json")["passed"]
            for case in read(results/"plan.json")["prompts"]:
                path=results/"receipts"/f"{case['key']}.json"
                receipt=read(path)
                assert receipt["passed"] and receipt["input_sha256"]==case["input_sha256"]
                key=case["key"]
                assert key not in self.prompt_receipts
                self.prompt_receipts[key]=receipt
                if not receipt["prefixes"]:
                    continue
                signals=results/"features"/f"{key}.npz"
                hist=results/"history"/f"{key}.json"
                old=case["archived"]
                if old:
                    previous=archive/"results/dense"
                    prior_receipt=read(previous/"receipts"/f"{key}.json")
                    branch_path=previous/"prefixes"/f"{key}.json"
                    old_features=previous/"features"/f"{key}.npz"
                    assert prior_receipt["output_sha256"]==receipt["output_sha256"]
                    with np.load(old_features,allow_pickle=False) as old_npz:
                        baseline={k:old_npz[k] for k in ("exact","cheap","mtp","target_hidden")}
                    if verify:
                        assert file_hash(branch_path)==prior_receipt["prefix_sha256"]
                        assert file_hash(old_features)==prior_receipt["feature_sha256"]
                else:
                    branch_path=results/"branches"/f"{key}.json"
                    baseline={}
                    if verify:
                        assert file_hash(branch_path)==receipt["branches_sha256"]
                if verify:
                    assert file_hash(signals)==receipt["feature_sha256"]
                    assert file_hash(hist)==receipt["history_sha256"]
                rows={x["position"]:x for x in read(branch_path)}
                history=read(hist)
                feedback=History()
                h=0
                this=[]
                with np.load(signals,allow_pickle=False) as raw:
                    # NPZ stores the largest member uncompressed, so indexing needs no copies of untouched layers.
                    telemetry={k:raw[k] for k in raw.files if k not in {"bank","native_read"}}
                for j,pos in enumerate(telemetry["position"].tolist()):
                    row=rows[pos]
                    assert telemetry["candidates"][j,0]==row["anchor"]
                    while h<len(history) and history[h]["position"]<pos:
                        previous=history[h]
                        assert previous["position"]+previous["committed"]<=pos
                        feedback.observe(3,previous["accepted"],previous["committed"])
                        h+=1
                    assert history[h]["position"]==pos
                    failures,times_n,times_s,accepted,survival,extra=variant_labels(row)
                    entry=dict(index=len(self.meta),key=key,group=case["group"],role=case["role"],archived=old,
                               position=pos,prefix=row["prefix_sha256"],prompt_id=case["prompt_id"],
                               input_sha256=case["input_sha256"],y4=int(extra[0]),y5=int(extra[1]),
                               y6=int(extra[2]),y7=int(extra[3]),accepted_length=int(survival.sum()),
                               conditioned_observed=[True,*survival[:-1].tolist()],**failures)
                    self.audit.append(entry)
                    if any(failures.values()):
                        continue
                    self.meta.append(entry)
                    this.append(j)
                    if old:
                        # Check causal logits and the processed target position against the earlier run.
                        expected=baseline["mtp"][list(rows).index(pos),:3]
                        actual=telemetry["draft"][j]
                        assert np.array_equal(actual[:,-1],expected[:,-1])
                        np.testing.assert_allclose(actual[:,[0,1,2,3]],expected[:,[0,1,2,3]],rtol=2e-3,atol=2e-4)
                    else:
                        assert np.all(telemetry["candidates"][j,1:]==telemetry["draft"][j,:,-1])
                    entropy=baseline["mtp"][list(rows).index(pos),:,3] if old else row["svip_continuation_entropy"]
                    if not old:
                        np.testing.assert_allclose(entropy[:3],telemetry["draft"][j,:,3],rtol=.002,atol=.0002)
                    context=[np.log1p(case["prompt_tokens"]),np.log1p(pos),np.log1p(case["prompt_tokens"]+pos),
                             np.log1p(feedback.total),case["group"]=="speed32"]
                    exact=baseline["exact"][list(rows).index(pos)] if old else telemetry["exact"][j]
                    cheap=baseline["cheap"][list(rows).index(pos)] if old else telemetry["cheap"][j]
                    values=dict(context=context,history=feedback.features(),q=feedback.q,
                           draft=telemetry["draft"][j],draft_hidden=telemetry["draft_hidden"][j],
                           embedding=telemetry["draft_embedding"][j],target=telemetry["target_hidden"][j],
                           simple=stats(exact,cheap),rms=telemetry["state_rms"][j],
                           candidate=telemetry["candidates"][j],commit=times_n,sec=times_s,accepted=accepted,
                           survival=survival,extra=extra,ring=telemetry["ring"][j],
                           flush=float(row["physical_ring"][2]),svip_entropy=entropy)
                    for col,val in values.items():
                        columns.setdefault(col,[]).append(val)
                if this:
                    self.shards.append((signals,np.asarray(this)))
        assert self.meta and len({r["prefix"] for r in self.meta})==len(self.meta)
        self.cols={k:np.asarray(x,dtype=np.float32) for k,x in columns.items()}
        assert all(np.isfinite(v).all() for k,v in self.cols.items() if k!="history")
        self.key=np.array([r["key"] for r in self.meta])
        self.group=np.array([r["group"] for r in self.meta])
        self.role=np.array([r["role"] for r in self.meta])
        self.audit_counts=Counter(k for r in self.audit for k in (
            "unstable","nonnested","reference_disagreement","nonmonotonic","eos_branch","boundary") if r[k])

    def view(self,layout,rank,kind="bank"):
        key=(tuple(layout),rank,kind)
        if key in self.buffers:
            return self.buffers[key]
        pairs=np.asarray(layout,dtype=int)
        selected=[]
        for path,local in self.shards:
            member=mapped_member(path,kind)
            part=member[local[:,None],pairs[None,:,0],pairs[None,:,1],:rank]
            if kind=="bank":
                part=part[...,:rank].copy()
            selected.append(part)
        value=np.concatenate(selected)
        if len(self.buffers)>22:
            self.buffers.pop(next(iter(self.buffers)))
        self.buffers[key]=value
        return value

    def coarse(self):
        out=[]
        for path,local in self.shards:
            bank=mapped_member(path,"bank")
            rms=self.cols["rms"][sum(len(x) for x in out):sum(len(x) for x in out)+len(local)]
            x=bank[local,:,:,:2,:2].reshape(len(local),bank.shape[1],bank.shape[2],4)
            out.append(x/np.maximum(rms[...,None],1e-5))
        return np.concatenate(out)

    def folds(self,with_final=False):
        n=len(self.meta)
        assigned=np.full(n,-1,int)
        development=self.role=="development"
        for g in ("speed8","speed32"):
            keys=sorted(set(self.key[development&(self.group==g)]),
                       key=lambda k:sha256(("gdn-reader-group-fold-v1:"+k).encode()).digest())
            for i,k in enumerate(keys):
                assigned[self.key==k]=i%4
        for f in range(4):
            yield f"fold{f}",development&(assigned!=f),development&(assigned==f)
        if with_final:
            yield "frozen",development,~development
