"""Read-only CPU preflight for the 384-request matched GDN experiment."""
import argparse, csv, hashlib, io, json, subprocess
from collections import Counter
from pathlib import Path

BASE = "bb4bff9792fa0a50ff3f4f74e4e292d721cc71e4"
PACK = Path(__file__).resolve().parent
R = "results/gdn_4b_512_20261223_1354/"
P = "results/gdn_mtp_p1_20261218_1557/"
C = "results/gdn_mtp_v3_decision_audit_20261217_1031/"
MANIFEST = R+"plan/GDN_4B_32_manifest.csv"
GROUPS = {"8K":"speed8","32K":"speed32"}
CORE = ("M1","STATIC","TAU40","NOLOCK","C500")
ARMS = {"9B": CORE, "4B": CORE+("M2","V3")}
HASH = {
 MANIFEST:"5e9bf3b44ffed37152b6ecb1ac1ffafb2ce4aa4c42637a536263b2c9d5621839",
 R+"data/4B/requests.csv":"bf63b3c4db1139d931251a693771042adb6e18e9245db399c44c49be530dbb0f",
 R+"data/9B/requests.csv":"20268c047bad403150097961799fc0d6255118be93401dcfd99254649ace2d97",
 R+"data/4B/binding512.json":"ca9cc92cf283bc7fa0335ad7ae1e805c09269863c005a53ccc8a278f7b8ccfc9",
 P+"tables/cases.csv":"9a04bcc7a7e44d1ecb1edb60dc5fe1fd3c6b3c1e94b29ef853c315baf74bfc0c",
 P+"public/formal/folds.json":"7e561aa0d9bc5d4068621b73463252749a124515a964a084b430117afd7f0774",
 C+"methods.json":"f4417938fdfa448e2551ee46940f388f8c4ea940b7123bcdb2377d244c49f5b6",
 C+"calibration.csv":"4efef8a9186c9e7f2e477b7251aebddb27e953cc38163369d9c46af102006c12",
}
def must(ok, msg):
    if not ok:
        raise ValueError(msg)
def sha(b):
    return hashlib.sha256(b).hexdigest()
def read(repo, name):
    path = repo/name
    raw = path.read_bytes() if path.is_file() else b""
    if sha(raw)!=HASH[name]:
        raw = subprocess.check_output(["git","-C",str(repo),"show",BASE+":"+name])
        print("Using pinned Git object. Recheck deployed bytes:",name)
    must(sha(raw)==HASH[name],"source checksum mismatch: "+name)
    return raw.decode("utf-8-sig")
def rows(repo, name):
    return list(csv.DictReader(io.StringIO(read(repo,name))))
def validate(repo):
    q=rows(repo,MANIFEST)
    F=json.loads(read(repo,P+"public/formal/folds.json"))
    must(len(q)==len({p["key"]for p in q})==len({p["input_sha256"]for p in q})==32,"manifest size")
    must(len({(p["gpu"],p["context"],p["entropy"],p["fold"]) for p in q})==32,"strata")
    for p in q:
        f=F[p["key"]]
        must(p["gpu"] in ("0","1") and p["entropy"] in ("low","high") and int(p["fold"]) in range(4),"invalid stratum")
        must(f["panel"]=="main" and GROUPS[p["context"]]==f["group"] and p["entropy"]==f["entropy"]
             and int(p["fold"])==f["fold"] and int(p["input_tokens"])==f["length"]
             and p["input_sha256"]==f["input_sha256"] and p["max_new_tokens"]=="4096","P1 mismatch "+p["key"])
    cal=json.loads(read(repo,C+"methods.json"))["calibration"]
    grid=rows(repo,C+"calibration.csv")
    heads=json.loads(read(repo,R+"data/4B/binding512.json"))["heads"]
    for g in GROUPS.values():
        c,h=cal[g],heads[g]
        must(c["heads"]==h["M1"]==h["M2"] and c["c5"]==h["M1_charge"]!=h["M2_charge"],"head/price "+g)
        must(c["choices"]["C4"]==0.4 and h["schedule"]==list(range(1,15)),"schedule/calibration")
        cand=[row for row in grid if row["group"]==g and row["method"]=="C4"]
        must(len(cand)==9 and float(max(cand,key=lambda r:float(r["train_tps"]))["threshold"])==0.4,"C4 grid")
    refs={}
    for model in ARMS:
        past=rows(repo,R+"data/"+model+"/requests.csv")
        a={(r["key"],r["method"]):r for r in past}
        must(len(a)==len(past)==(736 if model=="4B" else 704),"historical count")
        if model=="9B":
            cards={p["key"]:p["gpu"] for p in q}
            for r in rows(repo,P+"tables/cases.csv"):
                if r["method"]=="linear" and r["device"]==cards.get(r["key"]):
                    a[r["key"],"linear"]=r
        for p in q:
            k=p["key"]
            ar=a[k,"ar"]
            refs[model,k]=ar
            for v in (["ar","linear11","linearM211","v3"] if model=="4B" else ["ar","linear11","linear","v3"]):
                r=a[k,v]
                must(r["device"]==p["gpu"] and r["input_tokens"]==p["input_tokens"]
                     and r["input_sha256"]==p["input_sha256"] and all(r[t]==ar[t] for t in
                     ("output_tokens","output_sha256","stop","decode_tokens")),"historical mismatch: "+k+" "+v)
    return q,refs,F

def queue(q):
    jobs=[]
    for gpu in ("0","1"):
        seq=0
        prompts=sorted((p for p in q if p["gpu"]==gpu),key=lambda p:int(p["order_on_card"]))
        must([int(p["order_on_card"]) for p in prompts]==list(range(1,17)),"order")
        for model,arms in ARMS.items():
            n=len(arms)
            order=[0]+[z for x in range(1,(n+1)//2) for z in (x,-x)]
            for p in prompts:
                block=int(p["fold"])+4*(int(p["entropy"]=="high")+2*int(p["context"]=="32K")+4*int(gpu))
                offsets=order[::-1] if (block%16//n)%2 else order
                for pos,off in enumerate(offsets,1):
                    seq+=1
                    arm=arms[(block+off)%n]
                    j=dict(job_id=f"gdn384-{model}-g{gpu}-{seq:03}-{arm}",gpu=gpu,card_sequence=seq,
                           model=model,order_on_card=p["order_on_card"],slot=pos,key=p["key"],
                           context=p["context"],entropy=p["entropy"],fold=p["fold"],arm=arm,
                           input_tokens=p["input_tokens"],max_new_tokens=p["max_new_tokens"],
                           input_sha256=p["input_sha256"])
                    jobs.append({k:str(v) for k,v in j.items()})
        must(seq==192,"GPU count")
    must(len({j["job_id"]for j in jobs})==len({(j["model"],j["key"],j["arm"])for j in jobs})==len(jobs)==384,"job ids")
    for mod,arms in ARMS.items():
        for gpu in ("0","1"):
            for v in arms:
                counts=Counter(j["slot"] for j in jobs if j["model"]==mod and j["gpu"]==gpu and j["arm"]==v)
                must(sum(counts.values())==16 and len(counts)==len(arms) and max(counts.values())-min(counts.values())<=1,"slot balance")
    return jobs
def csv_bytes(jobs):
    buf=io.StringIO(newline="")
    writer=csv.DictWriter(buf,fieldnames=list(jobs[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(jobs)
    return buf.getvalue().encode()
def check(repo):
    q,refs,F=validate(repo)
    jobs=queue(q)
    must(csv_bytes(jobs)==(PACK/"jobs_384.csv").read_bytes().replace(b"\r\n",b"\n"),"queue has changed")
    return q,refs,F,jobs
if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo",type=Path,required=True)
    args=ap.parse_args()
    q,refs,F,jobs=check(args.repo)
    print("PASS | 32 prompts | 64 A1 references | 9B 160 + 4B 224 | 192 per GPU | per-card slot imbalance <= 1")
    print("CPU validation of historical receipts and planned jobs only. No new GPU results.")
