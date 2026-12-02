"""Assign only untouched question/seed blocks to their new devices."""
import json
import shutil
from pathlib import Path
from prepare import B, LEG, LG0, LG1, RG, GPROTO, KPROTO, read, sha, write

OPS = B / "run/fleet_swap_20261202"
EXT = B / "cohorts/kda_176k_canonical60"
NEW = B / "cohorts/kda_176k_canonical60_fleet_20261202"
EXP_SHA = "b3bfe3d96c7865d8e61e7aff4fef2ada2148bdac132b05a4c9d5490c5520d4f0"


def make():
    dest=OPS/"assignment.json"
    if dest.exists():
        existing=read(dest)
        assert existing["kda_old_plan"]==sha(EXT/"assignment.json") and existing["cutoff"]==sha(OPS/"rental-cutoff.json")
        return
    cut=read(OPS/"rental-cutoff.json")
    old=read(EXT/"assignment.json")
    assert sha(EXT/"run/kda/endpoint_protocol.json")==old["protocol_sha256"]==EXP_SHA
    assert sha(LEG/"run/kda/endpoint_protocol.json")==KPROTO
    assert sha(B/"run/gdn_sglang/endpoint_protocol.json")==GPROTO
    methods=old["methods"]
    keep={}
    pending={}
    for slot in ("slot0","slot1"):
        assert cut[slot]["device"]==old["devices"][slot]["uuid"]
        keep[slot]={tuple(p) for p in cut[slot]["keep"]}
        group={(q,s) for q in old["questions"][slot] for s in old["seeds"] if not (q>=11 and s==1)}
        assert keep[slot]<=group
        pending[slot]=group-keep[slot]
        for q,s in pending[slot]:
            assert not any((EXT/"run/kda/endpoints/formal"/f"aime26_{q:02}"/str(s)/m/"start.json").is_file() for m in methods)
    future=sorted(set.union(*pending.values()))
    assert len(future)==22
    own=[(q,s) for q in old["questions"]["origin"] for s in old["seeds"] if q<11 or s!=1]
    orig_todo=sum(not all((EXT/"run/kda/endpoints/formal"/f"aime26_{q:02}"/str(s)/m/"score.json").is_file() for m in methods) for q,s in own)
    load=[0,orig_todo]
    extra=[[],[]]
    groups={q:[p for p in future if p[0]==q] for q in sorted({q for q,_ in future})}
    for q,pairs in sorted(groups.items(), key=lambda row:(-len(row[1]),row[0])):
        i=min(range(2),key=lambda k:(load[k],k))
        extra[i].extend(pairs)
        load[i]+=len(pairs)
    assert set(extra[0]).isdisjoint(extra[1]) and set(extra[0]+extra[1])==set(future)
    gp=read(B/"run/gdn_sglang/endpoint_protocol.json")
    assert gp["historical_seeds"]==[1,2] and len(gp["formal_methods"])==8
    for n in range(1,31):
        group=B/"run/gdn_sglang/endpoints/formal"/f"aime26_{n:02}"/"2"
        assert not list(group.glob("*/start.json")),group
    for n in ("study.py","score.py","endpoint_protocol.py","run.sh"):
        target=NEW/n
        target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists():
            shutil.copy2(EXT/n,target)
        assert sha(target)==sha(EXT/n)
    ep=NEW/"run/kda/endpoint_protocol.json"
    ep.parent.mkdir(parents=True,exist_ok=True)
    if not ep.exists():
        shutil.copy2(EXT/"run/kda/endpoint_protocol.json",ep)
    assert sha(ep)==EXP_SHA
    data=dict(kda_old_plan=sha(EXT/"assignment.json"),cutoff=sha(OPS/"rental-cutoff.json"),models={
        "gdn":dict(protocol=GPROTO, methods=gp["formal_methods"], devices={"slot0":"GPU-"+RG[0],"slot1":"GPU-"+RG[1]},
                   pairs={"slot0":[[n,2] for n in range(1,31,2)],"slot1":[[n,2] for n in range(2,31,2)]}),
        "kda":dict(protocol=EXP_SHA, legacy_protocol=KPROTO, methods=methods, devices={"ling0":"GPU-"+LG0,"ling1":"GPU-"+LG1},
                   pairs={"ling0":sorted(extra[0],key=lambda v:(v[1],v[0])),"ling1":sorted(extra[1],key=lambda v:(v[1],v[0]))},
                   continued_origin=[list(i) for i in own], kept_on_rental={k:sorted(v) for k,v in keep.items()})})
    write(dest,data)


if __name__=="__main__":
    make()

