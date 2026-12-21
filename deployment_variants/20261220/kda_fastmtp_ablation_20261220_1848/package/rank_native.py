"""Prepare a fixed real-engine schedule and score actual measurements. Never simulates latency."""
import argparse,csv,hashlib,json,os,random
from pathlib import Path
from collections import Counter
import numpy as np
from design import ensure,digest

REF_SHA_LF="6bda1691855233feaabfd3299820c93a729dc6561c52bb48805cc151433efd48"
BANDS=("8K","32K")
DEPTHS=(1,2,3,4,5)
REPS=(1,2,3)
FIELDS=("tag","sha","key","k","repeat","gpu","decode_n","decode_ns","n","total_ns","input_sha","output_sha","end")

def reference(path):
    ensure(hashlib.sha256(path.read_text(encoding="utf-8").encode()).hexdigest()==REF_SHA_LF,
           "Expected the original P2.7 natural.csv (LF and CRLF supported)")
    ref={}
    with path.open(newline="") as f:
        for r in csv.DictReader(f):
            if r["arm"]!="A1":
                continue
            x=dict(key=r["key"],cell=r["cell"],band=r["cell"].split("-")[0],fold=int(r["fold"]),
                   input_sha=r["input_sha"],output_sha=r["output_sha"],n=int(r["n"]),end=r["end"])
            ensure(ref.setdefault(x["key"],x)==x,"Conflicting A1 references")
    ensure(len(ref)==32 and list(Counter((x["fold"],x["cell"]) for x in ref.values()).values())==[2]*16,
           "Expected the 32 exposed questions")
    return ref

def get_models(path):
    info=json.loads(path.read_text())
    manifest=json.loads((path.parent/"manifest.json").read_text())
    ensure(digest(manifest)==info["manifest"],"Inconsistent training manifest")
    rows=info["models"]
    ensure(len(rows)==3 and rows[0]["tag"]=="old_R4" and len({r["tag"] for r in rows})==3,
           "Need the historical R4 and two shortlisted training recipes")
    ensure(all(r["seed"]==446 for r in rows) and rows[0]["sha"]==manifest["incumbent"],"Unexpected weight selection")
    return rows,manifest["gpu"]

def schedule(ref,rows,gpu,depths):
    # Each block uses one loaded model and one k. Rotate head order across repeats.
    # For the same (k,repeat), all three runs process requests in exactly the same order.
    seq=0
    order=[(r,k) for ks in ((2,3,4),(1,5)) for r in REPS for k in ks]
    for rep,k in order:
        if k not in depths:
            continue
        keys=list(ref)
        random.Random(446+10*rep+k).shuffle(keys)
        for j in range(3):
            m=rows[(j+rep+k)%3]
            seq+=1
            for key in keys:
                yield dict(block=seq,tag=m["tag"],sha=m["sha"],key=key,k=k,repeat=rep,gpu=gpu)

def load_times(path,ref,rows,gpu,depths):
    idx={r["tag"]:i for i,r in enumerate(rows)}
    ks={v:i for i,v in enumerate(depths)}
    prompts={key:i for i,key in enumerate(ref)}
    times=np.zeros((len(rows),len(prompts),len(ks),2),dtype=np.float64)
    seen=set()
    with path.open(newline="") as f:
        records=csv.DictReader(f)
        ensure(set(FIELDS)<=set(records.fieldnames or ()),"Missing timing columns. See FIELDS.")
        for r in records:
            tag,key,k,rep=r["tag"],r["key"],int(r["k"]),int(r["repeat"])
            ensure(tag in idx and key in ref and k in ks and rep in REPS,"Unexpected run ID")
            uid=(tag,key,k,rep)
            ensure(uid not in seen,f"Duplicate run {uid}")
            seen.add(uid)
            q=ref[key]
            ensure(r["sha"]==rows[idx[tag]]["sha"] and r["gpu"]==gpu,f"Weight or GPU mismatch {uid}")
            ensure(all(r[z]==q[z] for z in ("input_sha","output_sha","end")),f"Reference mismatch {uid}")
            dn,dt,n,tot=map(int,(r["decode_n"],r["decode_ns"],r["n"],r["total_ns"]))
            ensure(0<dn==n-1 and n==q["n"] and 0<dt<tot,f"Invalid timing or token count {uid}")
            times[idx[tag],prompts[key],ks[k]] += [dt/1e9,tot/1e9]
    ensure(len(seen)==len(rows)*len(ref)*len(ks)*len(REPS),"Incomplete paired experiment")
    return times

def resample(qs,rng,B):
    # Row 0 is the unresampled experiment. Sample questions, keeping all arms, k and repeats paired.
    w=np.ones((B+1,len(qs)),dtype=float)
    groups=sorted({(q["cell"],q["fold"]) for q in qs})
    for g in groups:
        at=[i for i,q in enumerate(qs) if (q["cell"],q["fold"])==g]
        w[1:,at]=rng.multinomial(len(at),[1/len(at)]*len(at),size=B)
    return w

def calc_band(qs,tm,rows,depths,w,nrep=len(REPS)):
    # tm dimensions = model x question x k x timer. Counts are shared, so min time maximizes throughput.
    folds=np.asarray([q["fold"] for q in qs])
    tokens=np.array([[q["n"]-1,q["n"]] for q in qs],dtype=float)*nrep
    total=w@tokens
    results=[]
    fixed=[]
    cv=[]
    for r,x in zip(rows,tm):
        held=np.zeros_like(total)
        choices=[]
        for f in range(4):
            train=(folds!=f)
            test=~train
            pick=(w[:,train]@x[train,:,0]).argmin(axis=1)
            choices.append(int(depths[pick[0]]))
            for t in (0,1):
                measured=w[:,test]@x[test,:,t]
                held[:,t]+=np.take_along_axis(measured,pick[:,None],axis=1)[:,0]
        rates=total/held
        results.append(rates)
        cv.append(dict(tag=r["tag"],band=qs[0]["band"],k_by_heldout_fold=" ".join(map(str,choices)),
                       decode_tps=rates[0,0],e2e_tps=rates[0,1]))
        for j,k in enumerate(depths):
            decode,e2e=total[0]/x[:,j,:].sum(axis=0)
            fixed.append(dict(tag=r["tag"],band=qs[0]["band"],k=k,decode_tps=decode,e2e_tps=e2e))
    return np.asarray(results),fixed,cv

def rank(ref,rows,depths,times,B=10000):
    rng=np.random.default_rng(446)
    fixed,cv,ratios=[],[],[]
    for band in BANDS:
        select=[i for i,q in enumerate(ref.values()) if q["band"]==band]
        qs=[q for q in ref.values() if q["band"]==band]
        rates,fx,cs=calc_band(qs,times[:,select,:,:],rows,depths,resample(qs,rng,B))
        ratios.append(rates/rates[0:1])
        fixed.extend(fx)
        cv.extend(cs)
    joint=np.sqrt(ratios[0]*ratios[1])
    board=[]
    for i,r in enumerate(rows):
        delta=(joint[i,:,0]-1)*100
        # Two pre-specified comparisons with the incumbent on the aggregate, family error 5%.
        lo,hi=np.quantile(delta[1:],[.0125,.9875])
        board.append(dict(tag=r["tag"],R=r["k"],beta=r["beta"],lr=r["lr"],seed=r["seed"],sha=r["sha"],
                          gain_8K_pct=float((ratios[0][i,0,0]-1)*100),gain_32K_pct=float((ratios[1][i,0,0]-1)*100),
                          joint_pct=float(delta[0]),lo97_5_pct=float(lo),hi97_5_pct=float(hi),
                          e2e_joint_pct=float((joint[i,0,1]-1)*100)))
    ordered=sorted(board,key=lambda d:-d["joint_pct"])
    qualified=[r for r in ordered if r["tag"]!="old_R4" and r["lo97_5_pct"]>0 and r["joint_pct"]>0]
    full=tuple(depths)==DEPTHS
    decision=dict(development_only=True,depths=list(depths),complete_grid=full,bootstrap=B,point_leader=ordered[0],
                  recommendation=(qualified[0] if qualified else board[0]) if full else None,
                  evidence_over_incumbent=bool(qualified) if full else None,
                  caveat="Three trained weights on exposed questions. Not evidence of a global optimum or of a difference between challengers.")
    return fixed,cv,ordered,decision

def table(path,rows):
    with path.open("x",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def main():
    p=argparse.ArgumentParser()
    for k in ("reference","models","out"):
        p.add_argument("--"+k,type=Path,required=True)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--schedule",action="store_true")
    mode.add_argument("--csv",type=Path)
    p.add_argument("--depths",nargs="+",type=int,default=DEPTHS)
    a=p.parse_args()
    os.umask(0o077)
    depths=tuple(sorted(a.depths))
    ensure(depths in (DEPTHS,(2,3,4)),"Full k=1..5 or preliminary k=2,3,4 only")
    ref=reference(a.reference)
    rows,gpu=get_models(a.models)
    if a.schedule:
        entries=list(schedule(ref,rows,gpu,depths))
        a.out.mkdir(parents=True,exist_ok=True)
        table(a.out/"schedule.csv",entries)
        print("Real-engine requests to run:",len(entries))
        return
    times=load_times(a.csv,ref,rows,gpu,depths)
    fixed,cv,ordered,decision=rank(ref,rows,depths,times)
    a.out.mkdir(parents=True,exist_ok=True)
    table(a.out/"fixed.csv",fixed)
    table(a.out/"crossfit.csv",cv)
    table(a.out/"ranking.csv",ordered)
    decision.update(measurement_sha=hashlib.sha256(a.csv.read_bytes()).hexdigest(),
                    models_sha=hashlib.sha256(a.models.read_bytes()).hexdigest())
    with (a.out/"decision.json").open("x") as f:
        json.dump(decision,f,indent=2,allow_nan=False)
    print(json.dumps(decision,indent=2))

if __name__=="__main__":
    main()
