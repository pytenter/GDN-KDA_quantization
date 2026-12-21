"""Common training labels and staged FastMTP sweep. All indices are zero-based."""
from collections import Counter,defaultdict
from dataclasses import dataclass
import hashlib,json,random,math

DEPTHS=(2,3,4,5,6,8)
BETAS=(0.4,0.6,0.8,1.0)
LR=1e-5
SEEDS=(446,447,448)
def ensure(ok,why):
    if not ok:
        raise ValueError(why)

def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()

@dataclass(frozen=True)
class Setting:
    k:int
    beta:float
    lr:float
    @property
    def tag(self):
        return f"R{self.k}_b{round(10*self.beta):02}_lr{self.lr:.0e}"

REF=Setting(4,0.6,LR)
GRID=[REF]+[Setting(k,b,LR) for b in (0.6,0.8,1.0,0.4) for k in (4,5,6,8,3,2) if Setting(k,b,LR)!=REF]

def positions(starts):
    # Exact multiset from the historical four-step contribution, including overlaps.
    return Counter(t+j for t in starts for j in range(4))

def tile(first,stop,starts,k,doc,seed):
    """Create real-input recurrent chains. Weight zero for bridge tokens not in the original plan."""
    ensure(k in DEPTHS and starts and min(starts)>=first and max(starts)+4<=stop,"Invalid label range")
    d=min(k,stop-first)
    # One offset per document. LCM(2,3,4,5,6,8) = 120.
    phase=(int(digest([seed,doc])[:15],16)%120)%d
    by_start=defaultdict(lambda:[0]*d)
    target=positions(starts)
    for t,m in sorted(target.items()):
        anchor=first+((t-first+phase)//d)*d-phase
        anchor=max(first,min(anchor,stop-d))
        by_start[anchor][t-anchor]+=m
    restored=Counter()
    for a,ws in by_start.items():
        ensure(first<=a and a+d<=stop,"Out of response")
        for j,n in enumerate(ws):
            if n:
                restored[a+j]+=n
    ensure(restored==target,"Unequal labels")
    keys=sorted(by_start)
    return keys,[by_start[a] for a in keys]

def read_plan(path,docs):
    with open(path,encoding="utf-8") as f:
        raw=[json.loads(s) for s in f if s.strip()]
    index={p.stem:(p,m,n) for p,m,n in docs}
    ensure(len(index)==len(docs)==len(raw),"Need one window list per eligible training document")
    plan=[]
    seen=set()
    for doc,starts in raw:
        ensure(doc in index and doc not in seen,"Unknown or duplicate train doc")
        p,m,n=index[doc]
        ensure(1<=len(starts)<=16 and all(type(x) is int and m+1<=x<=n-4 for x in starts),"Invalid shift")
        ensure(len(set(starts))==len(starts),"Duplicated starting point")
        seen.add(doc)
        plan.append((p,m,n,starts))
    return plan

def audit(plan):
    labels,unique,sha=0,0,[]
    for p,m,n,starts in plan:
        cnt=positions(starts)
        labels+=sum(cnt.values())
        unique+=len(cnt)
        sha.append([p.stem,sorted(cnt.items())])
    return dict(documents=len(plan),labels=labels,unique=unique,multiset=digest(sorted(sha)))

def sequence(plan,seed):
    order=list(plan)
    if seed!=SEEDS[0]:
        random.Random(seed).shuffle(order)
    return order

def loss(model,ids,hidden,chains,multiplicity,beta):
    import torch
    import torch.nn.functional as F
    device=ids.device
    m=torch.tensor(multiplicity,device=device,dtype=torch.float32)
    d=m.shape[1]
    a=torch.tensor(chains,device=device,dtype=torch.long)
    offs=torch.arange(d,device=device)
    y=ids[a[:,None]+offs]
    pred=model.rollout(ids,hidden,a,d,teacher=True)
    ensure(pred.shape[:2]==m.shape,"Bad training logits")
    # Within each document, coefficient proportional to count * beta**relative_step.
    # Skip intermediate logits in CE. Graphs through those states remain connected.
    use=m>0
    w=(m*(float(beta)**offs.float()))[use]
    ce=F.cross_entropy(pred[use].float(),y[use],reduction="none")
    return (w*ce).sum()/w.sum()

def key(row):
    return (-row["L5"],-row["L8"],-row["P3"],-row["L15"],row["k"],row["tag"])

def lr_stage(rows):
    best=[]
    for r in sorted(rows,key=key):
        if r["k"] not in [x["k"] for x in best]:
            best.append(r)
        if len(best)==2:
            break
    ensure(len(best)==2,"Need two distinct depths")
    return [Setting(r["k"],r["beta"],lr) for r in best for lr in (5e-6,2e-5)]

def select(rows):
    other=[Setting(r["k"],r["beta"],r["lr"]) for r in sorted(rows,key=key) if r["tag"]!=REF.tag]
    ensure(len(other)>=2 and other[0]!=other[1],"Need two distinct candidates")
    return [REF]+other[:2]

def consensus(triples):
    ranks=[]
    for tag,rows in triples.items():
        ensure(len(rows)==len(SEEDS) and {x["seed"] for x in rows}==set(SEEDS),"Incomplete seed set")
        summary=dict(tag=tag,k=rows[0]["k"],beta=rows[0]["beta"],lr=rows[0]["lr"])
        for metric in ("L5","L8","L15","P1","P2","P3","P4","P5"):
            vals=[s[metric] for s in rows]
            summary[metric]=sum(vals)/len(vals)
            summary["sd_"+metric]=math.sqrt(sum((v-summary[metric])**2 for v in vals)/(len(vals)-1))
        ranks.append(summary)
    return sorted(ranks,key=key)

def run_design(execute,stage):
    """execute(setting,seed) returns measured dev metrics, and may reuse a validated receipt."""
    first=[execute(s,SEEDS[0]) for s in GRID]
    if stage=="grid":
        return first,[],[]
    sweep=first+[execute(s,SEEDS[0]) for s in lr_stage(first)]
    if stage=="lr":
        return first,sweep,[]
    pool=select(sweep)
    triples={s.tag:[next(x for x in sweep if x["tag"]==s.tag)] for s in pool}
    for seed in SEEDS[1:]:
        for s in pool:
            triples[s.tag].append(execute(s,seed))
    return first,sweep,consensus(triples)
