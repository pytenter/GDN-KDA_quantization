"""CPU-only independent reference. No GPU launch, timing or model fitting."""
import argparse, csv, hashlib, json, math
from pathlib import Path
from check_384 import check, must, CORE, sha, GROUPS

TRAIN_IDS="8d8f7ada48b705cb813850fa0ae4050f555f7432ee6e117bba33f95a8d86d66c"

def action(arm,m,k):
    """-1 = generate one token and re-evaluate. Positive = final depth for this round."""
    must(arm in CORE,"unsupported arm")
    must(1<=m<=k<=15,"invalid depth")
    if m==15:
        return 15
    if arm=="NOLOCK":
        if k==m:
            return m
        return 15 if m==14 else -1
    if k>m+1:
        return -1
    if arm=="C500" and k==m:
        return m
    return m+1

def select(p,m,arm,charges):
    """p has 15 monotone survival probabilities. charges[k-1] is the frozen score penalty for k.
    For STATIC supply the static curve as p. For TAU40 use a slope of 0.4.
    Use the deployed floating-point score reduction for device comparisons near ties.
    """
    must(1<=m<=15 and len(p)==len(charges)==15 and arm in CORE,"selector inputs")
    must(all(0<=x<=1 for x in p) and all(a>=b for a,b in zip(p,p[1:])),"invalid survival curve")
    must(all(math.isfinite(x) for x in charges[m-1:]),"non-finite price")
    if arm=="TAU40":
        # In exact arithmetic, marginal gain must be strictly positive. Pick shortest maximizer.
        return m+sum(x>0.4 for x in p[m:])
    return max(range(m,16),key=lambda k: 1+math.fsum(p[:k])-charges[k-1])

def tests():
    checks=0
    for m in range(1,16):
        for k in range(m,16):
            a = 15 if m==15 else (-1 if k-m>=2 else m+1)
            want={"M1":a,"STATIC":a,"TAU40":a,"C500": k if k-m<2 else -1,
                  "NOLOCK": m if k==m else (-1 if m+1<15 else 15)}
            for arm,v in want.items():
                must(action(arm,m,k)==v,f"wrong action {arm} {m} {k}")
                checks+=1
    must(checks==600,"coverage")
    for m in range(1,15):
        for p in [0.0,0.35,0.375,0.4,0.41,1.0]:
            k=select([p]*15,m,"TAU40",list(range(15)))
            must(k==(15 if p>0.4 else m),"TAU40 tie handling")
    must(select([0.5]*15,3,"M1",[0.5*i for i in range(1,16)])==3,"shortest tied depth")
    must(action("M1",2,2)==3 and action("C500",2,2)==2,"extension")
    must(action("C500",2,3)==3 and action("NOLOCK",2,3)==-1,"early lock")
    must(action("NOLOCK",14,15)==15 and action("NOLOCK",14,14)==14,"terminal")
    print("PASS | 600 action cases plus threshold ties and boundary cases | CPU only")

def strval(t):
    return t.decode() if isinstance(t,bytes) else str(t)

def make_static(repo,archive,out):
    """Compute the two frozen curves locally from the authorized training archive only."""
    import numpy as np
    q,_,folds,_=check(repo)
    with np.load(archive,allow_pickle=False) as z:
        group,pid,L,keys=[z[k][:2852] for k in ("group","prompt_id","L","key")]
    must(all(v.shape==(2852,) for v in (group,pid,L,keys)),"unexpected strict array shape")
    ids=set(map(strval,pid))
    must(len(ids)==128 and sha(("\n".join(sorted(ids))+"\n").encode())==TRAIN_IDS,"wrong train ids")
    must(ids.isdisjoint(folds[p["key"]]["prompt_id"] for p in q),"prompt overlap")
    must(set(map(strval,keys)).isdisjoint(p["key"] for p in q),"key overlap")
    must(np.isfinite(L).all() and (L==np.floor(L)).all() and L.min()>=0 and L.max()<=15,"invalid L")
    groups=np.array(list(map(strval,group)))
    curves={}
    for name,n in (("speed8",1382),("speed32",1470)):
        idx=groups==name
        must(idx.sum()==n and len(set(map(strval,pid[idx])))==64,"wrong training panel")
        counts=[int((L[idx]>=j).sum()) for j in range(1,16)]
        curves[name]={"n":n,"counts":counts,"survival":[c/n for c in counts]}
    h=hashlib.sha256()
    with archive.open("rb") as f:
        for chunk in iter(lambda:f.read(2**20),b""):
            h.update(chunk)
    payload={"training_archive_sha256":h.hexdigest(),"train_idset_sha256":TRAIN_IDS,"curves":curves}
    with out.open("x",encoding="utf-8") as f:
        json.dump(payload,f,indent=2)
        f.write("\n")
    print("Static curves written",out,sha(out.read_bytes()))

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ("repo","strict","out"):
        ap.add_argument("--"+name,type=Path)
    a=ap.parse_args()
    tests()
    if any((a.repo,a.strict,a.out)):
        must(all((a.repo,a.strict,a.out)),"provide --repo, --strict and new --out together")
        make_static(a.repo,a.strict,a.out)
