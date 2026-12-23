"""CPU preflight and coverage check for the 4B supplement. Python 3.9+, standard library."""
import argparse
import csv
import hashlib
import io
import json
import math
import subprocess
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = "b660e474bee9fb9979ae50f25601a589472af04d"
PREV = "results/gdn_4b_m1_32_20261221_2314/"
CAL = "results/gdn_4b_transfer_20261221_2040/data/"
MAN = "GDN_4B_32_manifest.csv"
SHA = {
    PREV+"plan/"+MAN: "5e9bf3b44ffed37152b6ecb1ac1ffafb2ce4aa4c42637a536263b2c9d5621839",
    PREV+"plan/jobs_224.csv": "d79a3133338c612c864aae3242574d528725da4b917ebaef32d72fbfa26e35f9",
    PREV+"data/4B/requests.csv": "9a0ede0a678b94752e57705c5018195dc9ecdb0176361a82ce523bf5d86fd956",
    PREV+"data/4B/equivalence.csv": "bb555da4e4d0a1b1458a013581043a849f9d68f605d430a64b255c34a4b67a17",
    PREV+"data/4B/binding32.json": "188e875b06303e9eac50a3e8575e4fe10354cad9fe770e7a3f89e36ec9b14a48",
    CAL+"prices.json": "23660b58698055d5ffbc017400b2128f56880154e1897743f39685f6123ce83a",
    CAL+"binding.json": "d51229ccbf28b01fb85c82bde3d37cb8107f9095732b1a779fc8d217924eb354",
    CAL+"questions.json": "590f29917779789cf882231b649928d68ba12252a2d6063be99449f28e4a49fd"
}
GROUPS = [("low","8K"),("low","32K"),("high","8K"),("high","32K")]
FIRST = [[4,5,6,7],[3,4,5,6],[2,3,4,5],[1,2,3,4]]
BASIS = [0,1,15,2,14,3,13,4,12,5,11,6,10,7,9,8]
def need(ok, why):
    if not ok:
        raise ValueError(why)
def digest(data):
    return hashlib.sha256(data).hexdigest()
def readcsv(data):
    return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"),newline="")))
def original(repo, rel):
    raw=(repo/rel).read_bytes() if (repo/rel).is_file() else b""
    if digest(raw)!=SHA[rel]:
        # A checkout may have different line endings. Read the exact historical object without changing the checkout.
        raw=subprocess.check_output(["git","-C",str(repo),"show",BASE+":"+rel])
        print("Using pinned git object for",rel)
    need(digest(raw)==SHA[rel],"SHA mismatch "+rel)
    return raw
def gindex(q):
    return GROUPS.index((q["entropy"],q["context"]))
def oldk(q):
    return sorted(int(q[k]) for k in ("first_fixed_k","candidate_k_a","candidate_k_b","candidate_k_c"))
def sf(q):
    return "svip-h16" if q["context"]=="8K" else "svip-h24"
def extras(q):
    return ["dv","specpp",sf(q),"v3","linearM211"]
def ident(q,m):
    return (q["gpu"],q["key"],m)
def identrow(r):
    return ident(r,r["method"])
def plan():
    data=(ROOT/MAN).read_bytes()
    need(digest(data)==SHA[PREV+"plan/"+MAN],"Wrong original manifest")
    Q=readcsv(data)
    need(len(Q)==len({q["key"] for q in Q})==len({q["input_sha256"] for q in Q})==32,"Duplicate or missing prompts")
    need({(gindex(q),int(q["fold"]),int(q["gpu"])) for q in Q}=={(g,f,d) for g in range(4) for f in range(4) for d in range(2)},"Strata mismatch")
    prev=set()
    jobs=[]
    checks=[]
    for gpu in range(2):
        sub=sorted((q for q in Q if q['gpu']==str(gpu)),key=lambda q:int(q['order_on_card']))
        need([int(q["order_on_card"])for q in sub]==list(range(1,17)),"Card order mismatch")
        def emit(q,seq,stage,m,slot,role):
            row={k:q[k]for k in ("gpu","order_on_card","key","entropy","context","fold","max_new_tokens","input_tokens","input_sha256")}
            row.update(job_id=f"{'F' if stage=='formal' else 'C'}{gpu}-{seq:03d}",card_sequence=str(seq),
                       stage=stage,method=m,slot=str(slot),role=role,
                       k=m[5:] if m.startswith("fixed") else "")
            return row
        seq=0
        positions=Counter()
        for q in sub:
            g=gindex(q)
            need(q["max_new_tokens"]=="4096" and int(q["input_tokens"])+4112<=40750 and oldk(q)==FIRST[g],"Budget or fixed grid mismatch")
            prev.update(ident(q,m) for m in ["ar","linear11","svip-tuned"]+["fixed"+str(k) for k in oldk(q)])
            ks=[k for k in range(1,16)if k not in oldk(q)]
            methods=["fixed"+str(k) for k in ks]+extras(q)
            roles=["missing_fixed_%02d"%j for j in range(1,12)]+["dv","specpp","s_fast","v3","m2"]
            shift=(4*int(q["fold"])+g+8*gpu)%16
            for slot,b in enumerate(BASIS,1):
                j=(shift+b)%16
                seq+=1
                jobs.append(emit(q,seq,"formal",methods[j],slot,roles[j]))
                positions[roles[j],slot]+=1
        need(seq==256 and len(positions)==256 and set(positions.values())=={1},"Unbalanced method order")
        # One prompt per card, entropy and context, picked by ID alone. Half before, half after.
        chosen=[]
        for g,(e,c) in enumerate(GROUPS):
            q=min((q for q in sub if gindex(q)==g),key=lambda q:digest(("gdn-control-446|"+q["key"]).encode()))
            is_end=(int(e=="high")+int(c=="32K")+gpu)%2
            chosen.append((is_end,g,q))
        seq=0
        for end,g,q in sorted(chosen):
            names=["linear11","svip-tuned","fixed4"]
            for slot in range(3):
                seq+=1
                m=names[(slot+g+gpu)%3]
                checks.append(emit(q,seq,"post" if end else "pre",m,slot+1,"drift"))
    ids={identrow(r)for r in jobs}
    need(len(ids)==len(jobs)==512 and len(prev)==224 and not ids & prev,"Old/new overlap")
    target={ident(q,m)for q in Q for m in ["ar","linear11","svip-tuned"]+["fixed"+str(k)for k in range(1,16)]+extras(q)}
    need(ids | prev == target and len(target)==736,"Coverage mismatch")
    need(len(checks)==len({identrow(r) for r in checks})==24 and all(identrow(r)in prev for r in checks),"Drift comparison missing")
    need(len({r['job_id']for r in jobs+checks})==536,"Duplicate job ID")
    need(Counter('fixed' if r['k'] else r['role']for r in jobs)==dict(fixed=352,dv=32,specpp=32,s_fast=32,v3=32,m2=32),"Wrong method counts")
    return Q,prev,jobs,checks
def check_repo(repo,Q,prev):
    src={rel:original(repo,rel)for rel in SHA}
    old=readcsv(src[PREV+"data/4B/requests.csv"])
    eq=readcsv(src[PREV+"data/4B/equivalence.csv"])
    sched=readcsv(src[PREV+"plan/jobs_224.csv"])
    need(len(old)==len(sched)==224 and {identrow(r)for r in old}==prev,"Historical execution mismatch")
    need(all(all(x[k]==v for k,v in s.items()) for s,x in zip(sched,old)),"Old jobs not aligned")
    need(len(eq)==192 and {(r["device"],r["key"],r["method"])for r in eq}=={i for i in prev if i[2]!="ar"},"Coverage of A1 checks")
    need(all(r[k]=="True" for r in eq for k in ("length_equal","ids_equal","stop_equal","sha_equal")),"A1 divergence")
    a1={(r["gpu"],r["key"]):r for r in old if r["method"]=="ar"}
    for r in old:
        base=a1[r["gpu"],r["key"]]
        need(all(r[c]==base[c]for c in ("input_sha256","output_tokens","output_sha256","stop","limit")),"Reference mismatch")
    hist=json.loads(src[CAL+"questions.json"])
    need(len(hist)==16 and not set(hist)&{q["key"] for q in Q},"Overlap with calibration")
    need(not {x["input_sha256"]for x in hist.values()} & {q["input_sha256"]for q in Q},"Calibration digest collision")
    prices=json.loads(src[CAL+"prices.json"])
    bands=json.loads(src[CAL+"binding.json"])["bands"]
    active=json.loads(src[PREV+"data/4B/binding32.json"])
    for g in ("speed8","speed32"):
        need(active[g]["heads"]==bands[g]["M1"]==bands[g]["M2"],"Head mismatch")
        need(active[g]["prices"]==bands[g]["M1_charge"],"M1 price mismatch")
        for m,v in (("M1",active[g]["price_vector"]),("M2",prices[g]["M2"]["charge"])):
            arr={str(i):v[i-1:] for i in range(1,15)}
            h=digest(json.dumps(arr,sort_keys=True,separators=(",",":")).encode())
            need(len(v)==15 and h==bands[g][m+"_charge"],"Invalid "+g+" "+m+" vector")
        need(bands[g]["M1_charge"]!=bands[g]["M2_charge"],"Price not changed")
    print("OK: verified 224 historical requests, 192 A1 receipts, no pilot overlap and both frozen controller price bindings.")
    return a1
def check_export(p,jobs,a1):
    actual=readcsv(p.read_bytes())
    need(len(actual)==512 and {identrow(r)for r in actual}=={identrow(r)for r in jobs},"New requests are incomplete, duplicate or include controls")
    for r in actual:
        ref=a1[r["gpu"],r["key"]]
        need(all(ref[k]==r[k] for k in ("input_sha256","output_tokens","output_sha256","stop","limit","decode_tokens","first_tokens")),"Unexpected output or limit")
        d,s,t=[float(r[k])for k in ("decode_seconds","seconds","ttft")]
        need(0<d<s and t>0 and math.isclose(d+t,s,rel_tol=1e-6,abs_tol=1e-6),"Time mismatch")
    print("OK: new receipt coverage and public A1 digests. Private token equality, clocks, runtime bindings and drift still require a separate audit.")
if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo",type=Path,help="Checkout of pytenter/GDN-KDA_quantization")
    ap.add_argument("--new",type=Path,help="Optional 512-row CSV using the old requests.csv fields. Requires --repo.")
    ap.add_argument("--generate",action="store_true",help="Recreate missing schedule files only")
    a=ap.parse_args()
    Q,prev,jobs,checks=plan()
    for name,items in [("jobs_512.csv",jobs),("controls_24.csv",checks)]:
        path=ROOT/name
        if a.generate and not path.exists():
            with path.open("x",encoding="utf-8-sig",newline="")as f:
                w=csv.DictWriter(f,fieldnames=list(items[0]));w.writeheader();w.writerows(items)
        need(readcsv(path.read_bytes())==items,"Wrong or modified queue: "+name)
    print("OK: 32 prompts, 512 new jobs (256/card), 352 missing fixed + 5 x 32, 24 separate drift checks, 736 unique planned requests after merge.")
    if a.new and not a.repo:ap.error("--new requires --repo")
    if a.repo:
        ref=check_repo(a.repo.resolve(),Q,prev)
        if a.new:check_export(a.new,jobs,ref)
