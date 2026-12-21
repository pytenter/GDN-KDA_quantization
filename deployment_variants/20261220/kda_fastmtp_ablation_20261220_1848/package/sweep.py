"""Sidecar for the *server's* already aligned Ling R4 trainer. No downloads."""
import argparse,csv,fcntl,gc,hashlib,json,math,os,random,sys,time,subprocess
from pathlib import Path
from collections import defaultdict
from dataclasses import asdict
import numpy as np
import torch
from design import (ensure,digest,read_plan,audit,tile,sequence,loss,GRID,REF,SEEDS,run_design,key)

BASE="43bda2b471817329b0d701e5e0c67996779b04cee377ac55205922b0cf960de6"

def filehash(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for block in iter(lambda:f.read(2**20),b""):
            h.update(block)
    return h.hexdigest()

def save(path,obj):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+"\n")
    tmp.replace(path)

def write_table(path,rows):
    tmp=path.with_suffix(".tmp")
    with tmp.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)

def gpu_check():
    # Require an explicit, single physical GPU. Never autoselect a device.
    u=os.environ.get("CUDA_VISIBLE_DEVICES","")
    ensure(u.startswith("GPU-") and "," not in u and len(u)==40,"Set CUDA_VISIBLE_DEVICES to the full spare GPU UUID")
    def smi(query):
        return subprocess.check_output(["nvidia-smi","-i",u,query,"--format=csv,noheader,nounits"],text=True).strip()
    info=smi("--query-gpu=uuid,name")
    ensure(u in info and "4090" in info,"Not the requested 4090")
    busy=smi("--query-compute-apps=pid")
    ensure(not busy or all(x.strip()==str(os.getpid()) for x in busy.splitlines()),"The designated GPU is busy")
    ensure(torch.cuda.is_available() and torch.cuda.device_count()==1,"Expect exactly one visible CUDA GPU")
    return u

def train(pilot,model,plan,s,seed,out):
    order=sequence(plan,seed)
    ensure(len(order)%2==0,"Expected even number of docs")
    steps=len(order)//2
    warm=math.ceil(.05*steps)
    params=[v for v in model.parameters() if v.requires_grad]
    opt=torch.optim.AdamW(params,lr=s.lr,betas=(.9,.95),weight_decay=0.,foreach=False)
    model.train()
    opt.zero_grad(set_to_none=True)
    mass=np.zeros(s.k)
    counts=np.zeros(s.k,dtype=int)
    noutputs=0
    short=0
    with (out/"trace.jsonl").open("x") as f:
        for i,(path,p,n,starts) in enumerate(order):
            update=i//2+1
            factor=update/warm if update<=warm else .5*(1+math.cos(math.pi*(update-warm-1)/max(1,steps-warm)))
            opt.param_groups[0]["lr"]=s.lr*factor
            ids,h=pilot.read_doc(path,model)
            ensure(len(ids)==n and len(h)==n-1,"Check row offsets in the feature reader")
            chains,m=tile(p+1,n,starts,s.k,path.stem,seed)
            d=len(m[0])
            short+=int(d<s.k)
            count=np.asarray(m).sum(0)
            counts[:d]+=count
            weights=count*(s.beta**np.arange(d))
            mass[:d]+=weights/weights.sum()
            noutputs+=d*len(chains)
            obj=loss(model,ids,h,chains,m,s.beta)
            ensure(torch.isfinite(obj).item(),"Nonfinite CE")
            (obj*.5).backward()
            norm=None
            if i%2==1:
                norm=float(torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True))
                opt.step()
                opt.zero_grad(set_to_none=True)
            print(json.dumps(dict(doc=path.stem,step=update,loss=obj.item(),lr=opt.param_groups[0]["lr"],
                                  norm=norm,chains=len(chains),labels=int(count.sum()))),file=f,flush=True)
            if (i+1)%64==0:
                print(s.tag,seed,"update",update,"of",steps,flush=True)
    ensure(int(counts.sum())==audit(order)["labels"],"Actual label count drift")
    return dict(trainable=sum(p.numel() for p in params),updates=steps,targets=int(counts.sum()),
                labels_by_depth=counts.tolist(),mean_weight_by_depth=(mass/len(order)).tolist(),
                actual_draft_outputs=noutputs,docs_shorter_than_k=short)

def metrics(csvfile):
    labels=defaultdict(list)
    keys=set()
    with csvfile.open(newline="") as f:
        for r in csv.DictReader(f):
            k=(r["doc"],int(r["first_unknown"]))
            v=int(r["L15"])
            ensure(k not in keys and 0<=v<=15,"Duplicated or invalid dev row")
            keys.add(k)
            labels[k[0]].append(v)
    ensure(len(labels)>0,"Missing dev data")
    def mean(fun):
        return float(np.mean([np.mean([fun(x) for x in vs]) for vs in labels.values()]))
    return {**{f"L{k}":mean(lambda x:min(k,x)) for k in (5,8,15)},
            **{f"P{k}":mean(lambda x:int(x>=k)) for k in range(1,6)},
            "pooled_L15":sum(map(sum,labels.values()))/len(keys),
            "dev_docs":len(labels),"dev_starts":len(keys),"dev_hash":digest(sorted(keys))}

def run(a):
    a.out.mkdir(exist_ok=True,parents=True)
    with (a.out/"sweep.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        return locked_run(a)

def locked_run(a):
    gpu=gpu_check()
    sys.path.insert(0,str(a.engine.resolve()))
    import pilot
    import ling_head
    for mod in (pilot,ling_head):
        ensure(Path(mod.__file__).resolve().parent==a.engine.resolve(),"Wrong upstream trainer module")
    ensure(filehash(a.base)==BASE,"Expected the original tiny-base MTP")
    groups,_=pilot.catalog(a.features,ling_head.Config())
    plan=read_plan(a.plan,groups["train"])
    summary=audit(plan)
    ensure((summary["documents"],summary["labels"],summary["unique"],len(groups["dev"]))==(512,32504,28569,64),
           "Not the historical R4 plan. Check the server's plan format and document index.")
    for seed in SEEDS:
        for k in sorted({s.k for s in GRID}):
            for path,p,n,starts in plan:
                tile(p+1,n,starts,k,path.stem,seed)
    fp=digest([(p.stem,filehash(p)) for p,_,_ in sorted(groups["train"]+groups["dev"])])
    manifest=dict(summary=summary,plan=filehash(a.plan),base=BASE,incumbent=filehash(a.incumbent),gpu=gpu,
                  target_index=filehash(a.target/"model.safetensors.index.json"),features=fp,
                  sources={f.name:filehash(f) for f in list(a.engine.glob("*.py"))+[Path(__file__),Path(__file__).with_name("design.py")]},
                  seeds=SEEDS,grid=[asdict(s) for s in GRID],torch=str(torch.__version__),eval_windows=4)
    signature=digest(manifest)
    man=a.out/"manifest.json"
    if man.exists():
        ensure(digest(json.loads(man.read_text()))==signature,"Run identity changed. Use a fresh output directory")
    else:
        save(man,manifest)
    print(summary,"preflight ok",flush=True)
    if a.stage=="check":
        return
    collected={}
    eval_hash=None
    def execute(s,seed):
        nonlocal eval_hash
        tag=s.tag if s else "old_R4"
        name=f"{tag}_s{seed}"
        finished=a.out/name
        rec=finished/"done.json"
        if rec.exists():
            blob=json.loads(rec.read_text())
            r=blob["metrics"]
            wt=finished/"model-mtp.safetensors" if s else a.incumbent
            ensure(blob["signature"]==signature and r["sha"]==filehash(wt) and r["tag"]==tag and r["seed"]==seed,
                   "Invalid cached result")
            ensure(blob["score_sha"]==filehash(finished/"dev.csv") and all(r[k]==v for k,v in metrics(finished/"dev.csv").items()),
                   "Cached scores changed")
        else:
            ensure(not finished.exists(),"Result directory without receipt")
            # A failed attempt is kept separately for diagnosis. Only the failed setting restarts.
            folder=a.out/(f".partial_{name}_{time.time_ns()}")
            folder.mkdir()
            gc.collect()
            torch.cuda.empty_cache()
            gpu_check()
            torch.cuda.reset_peak_memory_stats()
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            info={}
            if s:
                tic=time.monotonic()
                model=ling_head.load_ling(a.target,a.base,"cuda","full",BASE)
                ensure(sum(v.numel() for v in model.parameters() if v.requires_grad)==316604672,"Unexpected trainable count")
                info=train(pilot,model,plan,s,seed,folder)
                wt=folder/"model-mtp.safetensors"
                model.export(wt)
                sh=filehash(wt)
                torch.cuda.synchronize()
                seconds=time.monotonic()-tic
                del model
                gc.collect()
                torch.cuda.empty_cache()
            else:
                wt=a.incumbent
                sh=manifest["incumbent"]
                seconds=0.
            model=ling_head.load_ling(a.target,wt,"cuda","frozen",sh)
            tic=time.monotonic()
            pilot.evaluate(model,groups["dev"],4,folder/"dev.csv")
            torch.cuda.synchronize()
            eval_s=time.monotonic()-tic
            del model
            r=dict(tag=tag,seed=seed,**asdict(s or REF),**metrics(folder/"dev.csv"),sha=sh,
                   train_s=seconds,eval_s=eval_s,peak_GiB=torch.cuda.max_memory_allocated()/2**30)
            ensure(r["dev_docs"]==64 and (eval_hash is None or eval_hash==r["dev_hash"]),"Dev coverage drift")
            save(folder/"done.json",dict(signature=signature,metrics=r,training=info,score_sha=filehash(folder/"dev.csv")))
            folder.rename(finished)
        ensure(eval_hash is None or r["dev_hash"]==eval_hash,"Mismatched scoring starts")
        eval_hash=r["dev_hash"]
        collected[name]=r
        write_table(a.out/"progress.csv",list(collected.values()))
        print(name, "dev L5",round(r["L5"],5),"L15",round(r["L15"],5),flush=True)
        return r
    base=execute(None,446)
    print("Historical R4 L15, pooled and document-equal",base["pooled_L15"],base["L15"],flush=True)
    if a.stage=="baseline":
        return
    if a.stage=="first":
        execute(REF,446)
        return
    first,second,board=run_design(execute,a.stage)
    write_table(a.out/"grid.csv",sorted(first,key=key))
    if second:
        write_table(a.out/"all446.csv",sorted(second,key=key))
    if board:
        write_table(a.out/"three_seeds.csv",board)
        finalists=[base]+[collected[x["tag"]+"_s446"] for x in board[:2]]
        save(a.out/"to_native.json",dict(manifest=signature,models=finalists))
        print("Dev screening complete. Native throughput has NOT been measured by this script.")

def main():
    ap=argparse.ArgumentParser()
    for name in ("engine","target","base","incumbent","features","plan","out"):
        ap.add_argument("--"+name,type=Path,required=True)
    ap.add_argument("--stage",choices=("check","baseline","first","grid","lr","all"),default="all")
    os.umask(0o077)
    run(ap.parse_args())

if __name__=="__main__":
    main()
