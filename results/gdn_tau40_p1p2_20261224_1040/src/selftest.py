"""Offline contract test on pilot metadata and invented IDs only. Never produces receipts."""
from __future__ import annotations
import argparse
from collections import Counter
from pathlib import Path
from plan import (load_pilot,choose,schedule,check,FIXED,MODELS,TASKS,make_choice,
                  sha,PANEL,panel_bytes,validate_depths,ROLES)

def fixture(pilot):
    mod,panel=load_pilot(pilot)
    bank=[]
    for row in panel:
        bank.append(dict(row,user_messages=["test input "+row["unit"]]*(2 if row["dataset"]=="MT" else 1)))
    for ds,category,n in ([("MT",c,8) for c in sorted({r["category"] for r in panel if r["dataset"]=="MT"})]+
                          [("GSM","math",1015),("HE","code",132)]):
        for i in range(n):
            key=f"fake-{ds}-{category}-{i}"
            bank.append(dict(unit=key,source_id=str(i+5000),category=category,dataset=ds,
                             prompt_hash=sha(key.encode()),user_messages=[key]*(2 if ds=="MT" else 1)))
    return mod,panel,bank

def test(pilot):
    import tempfile
    from site_run import adapt
    _,panel,bank=fixture(pilot)
    for phase in ("P1","P2"):
        with tempfile.TemporaryDirectory() as tmp:
            staged=Path(tmp)
            check(len(adapt(pilot,staged,phase))==10,"staging mismatch")
            adapt(pilot,staged,phase)
    p,q=choose(bank,panel,{},set())
    check(sha(panel_bytes(p)[0])==PANEL,"wrong dev set")
    check({r["unit"] for r in p}.isdisjoint(x["unit"] for x in q),"cross-stage leak")
    check(q==choose(bank[::-1],panel,{},set())[1],"source order dependence")
    k={"9B":{"MT":1,"GSM":12,"HE":15},"4B":{"MT":2,"GSM":4,"HE":9}}
    dev=schedule(p,"P1")
    testq=schedule(q,"P2",k)
    for phase,rows in [("P1",dev),("P2",testq)]:
        bins=Counter()
        for j in rows:
            if j["stage"]!="SD":
                continue
            arm=j["method"]
            if phase=="P2" and arm in FIXED:
                check(arm=="fixed"+str(k[j["model"]][j["dataset"]]),"wrong physical method")
            bins[j["model"],j["gpu"],j["dataset"],arm,j["slot"]]+=1
        check(len(bins)==12*(len(ROLES[phase])-1)**2,"missing slots")
        check(set(bins.values())==({1} if phase=="P1" else {9,10}),"unbalanced method order")
    idx={}
    for j in dev:
        m,ds,u,t,a=j["model"],j["dataset"],j["unit"],j["turn"],j["method"]
        if a in FIXED:
            goal=k[m][ds]
            # Equal scores at depths 1 and 2 for 9B/MT must select 1.
            seconds=1 if int(a[5:])==goal or (goal==1 and a=="fixed2") else 5
            idx[m,u,t,a]=dict(dataset=ds,decode_tokens=100,decode_seconds=seconds,gpu=str(j["gpu"]))
    check(make_choice(idx)[0]==k,"pooled argmax or tie break")
    bad=dict(idx)
    bad.pop(next(iter(bad)))
    for fn in (lambda:make_choice(bad),lambda:validate_depths({}),lambda:schedule(q,"P2")):
        try:
            fn()
        except (ValueError,TypeError):
            continue
        raise RuntimeError("invalid selection accepted")
    print("PASS | public P1 identity | synthetic P2 IDs | 3264 + 6144 jobs | slot balance | six k incl. tie and k=15 | missing-data checks")

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot",type=Path,required=True)
    test(parser.parse_args().pilot)
