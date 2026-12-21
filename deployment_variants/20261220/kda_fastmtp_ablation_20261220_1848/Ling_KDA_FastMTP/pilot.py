"""Train a matched single-step / recurrent pair. Dev metrics here are offline only."""
from pathlib import Path
import argparse, csv, hashlib, json, math, os, random
import torch
from safetensors.torch import load_file
from ling_head import BASE_SHA, Config, load_ling, paired_loss, require, sha
from capture import meta

K = 4


def catalog(root,c):
    seen,signatures = set(),set()
    groups = {"train":[],"dev":[]}
    omitted = []
    for path in sorted(Path(root).glob("*.safetensors")):
        m,n,d = meta(path)
        sid = m["id"]
        require(sid not in seen and d==c.d,"Duplicate document or wrong hidden size")
        seen.add(sid)
        signatures.add(m["signature"])
        split,p = m["split"],int(m["prompt_len"])
        require(split in groups,"Invalid split")
        cap = K if split=="train" else 15
        if n-p<cap+1:
            omitted.append((sid,split,n-p))
            continue
        groups[split].append((path,p,n))
    require(len(signatures)==1 and all(groups.values()),"Mixed collection or no eligible train/dev records")
    return groups,omitted


def plan_for(rows,steps,windows,seed):
    require(steps>0 and windows>0,"Positive steps/windows required")
    rng = random.Random(seed)
    order = []
    for _ in range(steps):
        if not order:
            order = list(rows)
            rng.shuffle(order)
        path,p,n = order.pop()
        eligible = range(p+1,n-K+1)
        starts = rng.sample(eligible,min(windows,len(eligible)))
        yield path,starts


def read_doc(path,model):
    t = load_file(str(path),device="cpu")
    ids,h = t["ids"],t["h"]
    require(ids.dtype==torch.long and ids.min()>=0 and ids.max()<model.c.v,"Bad token ids")
    require(h.is_floating_point() and torch.isfinite(h).all(),"Invalid teacher feature")
    return ids.to(model.lm.device),h.to(model.lm.device,dtype=model.lm.dtype)


def learn(model,plan,recurrent,beta,lr,out,accum=1):
    """Use the last update without searching over evaluation prompts."""
    out = Path(out)
    out.mkdir(parents=True,exist_ok=False)
    params = [p for p in model.parameters() if p.requires_grad]
    require(params and accum>=1 and len(plan)%accum==0,"Invalid optimizer plan")
    optimizer = torch.optim.AdamW(params,lr=lr,betas=(0.9,0.95),weight_decay=0.0,foreach=False)
    optimizer.zero_grad(set_to_none=True)
    model.train()
    nsteps = len(plan)//accum
    with (out/"trace.jsonl").open("x") as log:
        for i,(path,starts) in enumerate(plan):
            update = i//accum+1
            warm = max(1,math.ceil(nsteps*.05))
            gain = min(1.,update/warm)
            if update>warm:
                phase = (update-warm-1)/max(1,nsteps-warm)
                gain = 0.5+0.5*math.cos(math.pi*phase)
            for g in optimizer.param_groups:
                g["lr"] = gain*lr
            ids,h = read_doc(path,model)
            start = torch.tensor(starts,dtype=torch.long,device=ids.device)
            loss,vec = paired_loss(model,ids,h,start,K,beta,recurrent)
            require(torch.isfinite(loss).item(),"Nonfinite loss")
            (loss/accum).backward()
            clip = None
            if (i+1)%accum==0:
                clip = float(torch.nn.utils.clip_grad_norm_(params,1.0,error_if_nonfinite=True))
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            row = dict(doc=path.stem,step=update,micro=i+1,targets=len(starts)*K,
                       loss=loss.item(),ce=vec.tolist(),lr=gain*lr,norm=clip)
            print(json.dumps(row),file=log,flush=True)
            if i%25==0:
                print(out.name,i+1,len(plan),round(loss.item(),4),flush=True)
    digest = model.export(out/"model-mtp.safetensors")
    return dict(sha256=digest,trainable=sum(v.numel() for v in params),updates=nsteps,
                labels=sum(len(s)*K for _,s in plan))


def lcp(pred,true):
    return pred.eq(true).long().cumprod(1).sum(1)


@torch.no_grad()
def evaluate(model,dev,windows,out):
    """Free recursion. No future tokens are passed to a single-start evaluation."""
    model.eval()
    ls = []
    with Path(out).open("x",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["doc","first_unknown","L15"])
        for path,p,n in dev:
            ids,h = read_doc(path,model)
            count = min(windows,n-p-15)
            if count<1:
                continue
            for j in range(count):
                b = p+1+((2*j+1)*(n-p-15))//(2*count)
                index = torch.tensor([b],device=ids.device)
                logits = model.rollout(ids[:b],h[:b-1],index,15,teacher=False)
                require(torch.isfinite(logits).all(),"Non-finite prediction")
                proposal = logits.argmax(-1)
                label = lcp(proposal,ids[b:b+15][None]).item()
                writer.writerow([path.stem,b,label])
                ls.append(label)
    require(ls,"No dev anchors")
    return {"starts":len(ls),"mean_L15":sum(ls)/len(ls),
            "survival":{str(k):sum(v>=k for v in ls)/len(ls) for k in range(1,16)}}


def main():
    ap = argparse.ArgumentParser()
    for k in ("target","base","features","out"):
        ap.add_argument("--"+k,type=Path,required=True)
    ap.add_argument("--steps",type=int,default=256,help="Optimizer updates per arm")
    ap.add_argument("--accum",type=int,default=2)
    ap.add_argument("--windows",type=int,default=16)
    ap.add_argument("--eval-windows",type=int,default=4)
    ap.add_argument("--seed",type=int,default=446)
    ap.add_argument("--beta",type=float,default=0.6)
    ap.add_argument("--lr",type=float,default=1e-5)
    ap.add_argument("--scope",choices=("full","shared"),default="full")
    ap.add_argument("--device",default="cuda")
    ap.add_argument("--arms",nargs="+",choices=("A","S1","R4"),default=["A","S1","R4"])
    a = ap.parse_args()
    require(a.accum>0 and a.lr>0 and a.eval_windows>0 and 0<a.beta<=1,"Invalid training parameters")
    require(sha(a.base)==BASE_SHA,"Base MTP digest mismatch")
    torch.manual_seed(a.seed)
    os.umask(0o077)
    groups,omitted = catalog(a.features,Config())
    plan = list(plan_for(groups["train"],a.steps*a.accum,a.windows,a.seed))
    schedule = "".join(json.dumps([p.stem,s])+"\n" for p,s in plan)
    fingerprint = hashlib.sha256()
    for p in sorted(a.features.glob("*.safetensors")):
        fingerprint.update((p.stem+sha(p)).encode())
    desc = dict(seed=a.seed,depth=K,beta=a.beta,lr=a.lr,scope=a.scope,steps=a.steps,accum=a.accum,
                schedule_sha=hashlib.sha256(schedule.encode()).hexdigest(),feature_sha=fingerprint.hexdigest(),
                eval_windows=a.eval_windows,base=BASE_SHA,train_docs=len(groups["train"]),dev_docs=len(groups["dev"]),
                omitted=omitted,torch=str(torch.__version__),code={name:sha(Path(__file__).with_name(name))
                      for name in ("ling_head.py","pilot.py","capture.py")})
    a.out.mkdir(parents=True,exist_ok=False)
    (a.out/"plan.jsonl").write_text(schedule)
    (a.out/"config.json").write_text(json.dumps(desc,indent=2))
    for arm in a.arms:
        torch.manual_seed(a.seed)
        if str(a.device).startswith("cuda"):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        out = a.out/arm
        model = load_ling(a.target,a.base,a.device,"frozen" if arm=="A" else a.scope)
        if arm!="A":
            result = learn(model,plan,arm=="R4",a.beta,a.lr,out,a.accum)
            del model
            # Evaluate the converted, reloaded weights, not the in-memory FP32 master.
            model = load_ling(a.target,out/"model-mtp.safetensors",a.device,"frozen",result["sha256"])
        else:
            out.mkdir()
            result = dict(sha256=BASE_SHA,updates=0,labels=0)
        result["dev_only"] = evaluate(model,groups["dev"],a.eval_windows,out/"dev.csv")
        if str(a.device).startswith("cuda"):
            result["allocated_peak_GiB"] = torch.cuda.max_memory_allocated()/2**30
        (out/"done.json").write_text(json.dumps(result,indent=2))
        print(arm,json.dumps(result),flush=True)
        del model


if __name__=="__main__":
    main()
