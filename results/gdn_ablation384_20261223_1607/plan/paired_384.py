"""Independent throughput check on normalized, privately verified, NEW receipts.
Example:
python3 -B paired_384.py --repo REPO --csv receipts_384.csv --out fresh_comparisons.csv
"""
from pathlib import Path
import argparse, csv, math
from collections import defaultdict
from check_384 import check, must, ARMS

PAIRS=[("M1","STATIC"),("M1","TAU40"),("C500","NOLOCK"),("M1","C500")]
EXTRA=[("M1","V3"),("M2","M1")]
FIELDS="job_id model gpu key arm input_sha256 output_sha256 stop output_tokens first_tokens seconds ttft decode_tokens decode_seconds ids_equal fresh".split()

def verify(repo,path):
    q,refs,F,jobs=check(repo)
    planned={r["job_id"]:r for r in jobs}
    with path.open(encoding="utf-8-sig",newline="") as f:
        data=csv.DictReader(f)
        must(set(FIELDS)<=set(data.fieldnames or []),"missing fields: "+str(set(FIELDS)-set(data.fieldnames or [])))
        tab={}
        seen=set()
        for r in data:
            jid=r["job_id"]
            must(jid in planned and jid not in seen,"unknown or duplicated job "+jid)
            seen.add(jid)
            job=planned[jid]
            must(all(job[s]==r[s] for s in ("model","gpu","arm","key","input_sha256")),"job mismatch "+jid)
            ar=refs[r["model"],r["key"]]
            must(all(r[k]==ar[k] for k in ("output_tokens","output_sha256","stop","first_tokens","decode_tokens")),"A1 mismatch "+jid)
            must(all(r[k].lower() in {"true","1"} for k in ("ids_equal","fresh")),"not verified or not new "+jid)
            t,d,b=[float(r[s]) for s in ("seconds","decode_seconds","ttft")]
            n,m,u=[int(r[s]) for s in ("output_tokens","decode_tokens","first_tokens")]
            must(all(math.isfinite(i) and i>0 for i in (t,d,b)) and math.isclose(t-b,d,abs_tol=1e-6,rel_tol=1e-7),"check clock "+jid)
            must(0<m<n<=4096 and u==1 and n-u==m,"check tokens "+jid)
            tab[r["model"],r["key"],r["arm"]]=(m,d,n,t)
    must(len(seen)==len(planned),"incomplete queue: "+str(len(seen))+"/384")
    return q,tab

def calculate(q,tab):
    import numpy as np
    q=sorted(q,key=lambda r:r["key"])
    ids=defaultdict(list)
    for idx,p in enumerate(q):
        ids[p["gpu"],p["context"],p["entropy"]].append(idx)
    must(len(ids)==8 and all(len(ix)==4 for ix in ids.values()),"bad strata")
    rng=np.random.Generator(np.random.PCG64(446))
    w=np.ones((10001,len(q)),dtype=np.float64)
    for group in sorted(ids):
        w[1:,ids[group]]=rng.multinomial(4,[0.25]*4,10000)
    out=[]
    for model,arms in ARMS.items():
        a=np.array([[tab[model,p["key"],m]for m in arms] for p in q])
        for s in ("all","8K","32K"):
            cells=defaultdict(list)
            for i,p in enumerate(q):
                if s in ("all",p["context"]):
                    cells[p["gpu"],p["context"]].append(i)
            idx=sorted(i for ix in cells.values() for i in ix)
            for metric,j in (("decode",0),("e2e",2)):
                unit=[]
                for ix in cells.values():
                    t=w[:,ix]@a[ix,:,j+1]
                    n=w[:,ix]@a[ix,:,j]
                    unit.append(np.log(n/t))
                score=np.mean(unit,axis=0)
                absrate=a[idx,:,j].sum(0)/a[idx,:,j+1].sum(0)
                for x,y in PAIRS+(EXTRA if model=="4B" else []):
                    i,k=arms.index(x),arms.index(y)
                    gain=np.expm1(score[:,i]-score[:,k])*100
                    lo,hi=np.quantile(gain[1:],[.025,.975])
                    d=a[idx,k,j+1]-a[idx,i,j+1]
                    adj=["",""]
                    if (x,y) in PAIRS and s=="all" and metric=="decode":
                        adj=np.quantile(gain[1:],[.05/16,1-.05/16])
                    out.append(dict(model=model,scope=s,metric=metric,n=len(idx),
                        numerator=x,denominator=y,tps_num=absrate[i],tps_den=absrate[k],
                        gain_pct=gain[0],lo95=lo,hi95=hi,lo_bonf8=adj[0],hi_bonf8=adj[1],
                        wins=int((d>0).sum()),ties=int((d==0).sum()),losses=int((d<0).sum())))
    return out
if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for arg in ["repo","csv","out"]:
        ap.add_argument("--"+arg,type=Path,required=True)
    args=ap.parse_args()
    out=calculate(*verify(args.repo,args.csv))
    with args.out.open("x",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,list(out[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(out)
    print("PASS | 384 unique receipts | 60 summary rows | recheck private tokens, timing and runtime logs separately")
