"""CPU-side planning, receipt validation and handover. No GPU calls or credentials."""
from __future__ import annotations
import argparse, collections, csv, hashlib, importlib.util, io, json, math, os, unicodedata
from pathlib import Path

PILOT = "890393652f7d963938d89ccada4faa2122c38b5c"
ORIGIN = "25e46afb49af9af87717ec143e9a1fe70e2c0f1e"
PREP = "c8ca2245b007936726f21839d7a8db702d61de2ac52eeab9c5ad44a65b6ad330"
PANEL = "7ee75eb9a8b29ab3db5ba0e69df7a8ad34667ae7845a6ed975a717debc0aeb74"
MODELS = ("9B", "4B")
TASKS = ("MT", "GSM", "HE")
FIXED = tuple(f"fixed{i}" for i in range(1,16))
TAU = "linearTau11"
OTHER = ("dv","specpp","svip-tuned","svip-h16","v3")
ROLES = {"P1":("ar",)+FIXED+(TAU,), "P2":("ar","BestFixed")+OTHER+(TAU,)}
ENGINE = FIXED+OTHER+(TAU,)
SIZES = {"P1":(16,32,32),"P2":(64,128,128)}
PHYSICAL = {"P1":3264, "P2":6144}
SEED = 446

def check(ok, msg):
    if not ok:
        raise ValueError(msg)

def dump(obj):
    return (json.dumps(obj,ensure_ascii=False,sort_keys=True,allow_nan=False,indent=2)+"\n").encode()

def sha(b):
    return hashlib.sha256(b).hexdigest()

def filehash(p):
    return sha(p.read_bytes())

def digest(s):
    return isinstance(s,str) and len(s)==64 and all(c in "0123456789abcdef" for c in s)

def read(p):
    return json.loads(p.read_bytes())

def csvread(p):
    with p.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))

def csvbytes(rows):
    f=io.StringIO()
    w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return f.getvalue().encode()

def put(p,data):
    if not isinstance(data,bytes):
        data=dump(data)
    p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():
        check(p.read_bytes()==data,"frozen artifact changed: "+str(p))
        return
    tmp=p.with_name(p.name+f".{os.getpid()}.part")
    try:
        with tmp.open("xb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        try:
            os.link(tmp,p)
        except FileExistsError:
            check(p.read_bytes()==data,"concurrent incompatible artifact")
    finally:
        tmp.unlink(missing_ok=True)

def phase_dir(root,stage):
    return root/(root.name+"_"+stage)

def tag(s):
    return sha(("446|"+s).encode())

def load_pilot(p):
    if (p/"GDN_TAU40_CrossTask").is_dir():
        p=p/"GDN_TAU40_CrossTask"
    check(filehash(p/"prepare.py")==PREP and filehash(p/"selection.csv")==PANEL,
          "use the original unmodified deployment at "+PILOT)
    spec=importlib.util.spec_from_file_location("audited_cross_task_pilot",p/"prepare.py")
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    check(mod.BASE==ORIGIN,"wrong source base")
    return mod,csvread(p/"selection.csv")

def normalized(messages):
    return sha(dump([" ".join(unicodedata.normalize("NFKC",s).casefold().split()) for s in messages]))

def choose(bank,old,exclude,prior_hashes):
    lookup={x["unit"]:x for x in bank}
    check(len(lookup)==len(bank),"duplicate source ID")
    check(all(digest(v) and k in lookup for k,v in exclude.items()),"bad evidence or unknown exclusion ID")
    dev=[]
    used=set()
    raw=set()
    norm=set(prior_hashes)
    for row in old:
        x=lookup[row["unit"]]
        check(all(str(x[k])==row[k] for k in ("dataset","category","source_id","unit","prompt_hash")),"pilot mismatch")
        dev.append(dict(x,gpu=int(row["gpu"]),fold=int(row["fold"])))
        used.add(row["unit"])
        raw.add(row["prompt_hash"])
        norm.add(normalized(x["user_messages"]))
    check(not used.intersection(exclude),"extra exclusions apply to the candidate pool only")
    for uid in exclude:
        norm.add(normalized(lookup[uid]["user_messages"]))
        raw.add(lookup[uid]["prompt_hash"])
    test=[]
    for ds in TASKS:
        groups=collections.defaultdict(list)
        for x in bank:
            if x["dataset"]==ds:
                groups[x["category"]].append(x)
        check(len(groups)==(8 if ds=="MT" else 1),"wrong strata")
        for ci,cat in enumerate(sorted(groups)):
            goal=8 if ds=="MT" else 128
            picked=0
            for x in sorted(groups[cat],key=lambda y:tag("P2|pick|"+y["unit"])):
                u=x["unit"]
                h=normalized(x["user_messages"])
                if u in used or u in exclude or x["prompt_hash"] in raw or h in norm:
                    continue
                if ds=="GSM":
                    check(int(x["source_id"])>=272,"GSM historical position")
                test.append(dict(x,gpu=(picked+ci)%2,fold=(picked//2)%4))
                used.add(u)
                raw.add(x["prompt_hash"])
                norm.add(h)
                picked+=1
                if picked==goal:
                    break
            check(picked==goal,f"eligible supply below plan: {ds} {cat}, got {picked}/{goal}")
    return dev,test

def panel_bytes(chosen):
    fields=("dataset","source_id","category","unit","prompt_hash","gpu","fold")
    a=csvbytes([{k:x[k] for k in fields} for x in chosen])
    b=b"".join((json.dumps(dict(unit=x["unit"],user_messages=x["user_messages"]),
                          ensure_ascii=False)+"\n").encode() for x in chosen)
    return a,b

def verify_panel(rows,stage):
    check(len({x["unit"] for x in rows})==len(rows)==len({x["prompt_hash"] for x in rows})==sum(SIZES[stage]),"panel size")
    for ds,n in zip(TASKS,SIZES[stage]):
        subset=[x for x in rows if x["dataset"]==ds]
        check(len(subset)==n and collections.Counter(int(r["gpu"]) for r in subset)=={0:n//2,1:n//2},"card balance")
        if ds=="MT":
            strata=collections.Counter((int(r["gpu"]),r["category"]) for r in subset)
            check(len(strata)==16 and set(strata.values())=={n//16},"MT balance")
        if ds=="GSM":
            check(all(int(r["source_id"])>=272 for r in subset),"GSM historical IDs")

def validate_depths(ks):
    check(set(ks)==set(MODELS),"six depth entries required")
    for m in MODELS:
        check(set(ks[m])==set(TASKS) and all(type(k) is int and 1<=k<=15 for k in ks[m].values()),"invalid depth")

def schedule(panel,stage,ks=None):
    verify_panel(panel,stage)
    if stage=="P2":
        validate_depths(ks)
    else:
        check(ks is None,"P1 cannot use a depth map")
    jobs=[]
    sd=ROLES[stage][1:]
    n=len(sd)
    per=16 if stage=="P1" else 64
    order=[0]+[(j+1)//2 if j%2 else n-j//2 for j in range(1,n)]
    for gpu in (0,1):
        seq=0
        for mi,m in enumerate(MODELS):
            queues={}
            for ds in TASKS:
                pieces=[r for r in panel if int(r["gpu"])==gpu and r["dataset"]==ds]
                pieces.sort(key=lambda r:tag(stage+"|order|"+m+"|"+r["unit"]))
                queues[ds]=[(x,t) for x in pieces for t in ([1,2] if ds=="MT" else [1])]
                check(len(queues[ds])==per,"wrong turn count")
            for kind in ("AR","SD"):
                for i in range(per):
                    j=(gpu+i+mi)%3
                    for ds in TASKS[j:]+TASKS[:j]:
                        r,turn=queues[ds][i]
                        shift=(i+gpu*(n//2)+3*TASKS.index(ds)+5*mi)%n
                        path=order[::-1] if n%2 and ((i//n+gpu+mi)%2) else order
                        methods=["ar"] if kind=="AR" else [sd[(s+shift)%n] for s in path]
                        for slot,role in enumerate(methods,1):
                            seq+=1
                            arm="fixed"+str(ks[m][ds]) if role=="BestFixed" else role
                            jobs.append(dict(job_id=f"ct446-{stage}-{m}-g{gpu}-{seq:04d}",
                                gpu=gpu,card_sequence=seq,model=m,stage=kind,dataset=ds,unit=r["unit"],
                                turn=turn,fold=r["fold"],slot=slot,method=arm,max_new_tokens=1024))
        check(seq==PHYSICAL[stage]//2,"per-card physical count")
    check(len(jobs)==len({r["job_id"] for r in jobs})==len({(r["model"],r["unit"],r["turn"],r["method"]) for r in jobs})==PHYSICAL[stage],"job uniqueness")
    return jobs

def write_queue(root,stage,ks=None):
    d=phase_dir(root,stage)
    seal=read(root/"design.json")
    src=d if stage=="P1" else root/"reserve"
    for name,field in (("selection.csv","selection_sha256"),("private/messages.jsonl","inputs_sha256")):
        check(filehash(src/name)==seal[stage][field],"panel changed: "+stage)
        if src!=d:
            put(d/name,(src/name).read_bytes())
    jobs=schedule(csvread(d/"selection.csv"),stage,ks)
    put(d/"jobs.csv",csvbytes(jobs))
    put(d/"queue.json",dict(base=PILOT,origin=ORIGIN,design_sha256=filehash(root/"design.json"),
        seed=SEED,sources=seal["sources"],models=MODELS,phase=stage,arms=ROLES[stage],
        engine_sd=ENGINE,physical=len(jobs),units=sum(SIZES[stage]),contexts_per_model=SIZES[stage][1]*3,
        jobs_sha256=filehash(d/"jobs.csv"),fixed_depth=ks,
        lock_sha256=filehash(root/"fixed.lock.json") if stage=="P2" else None,**seal[stage]))
    return d

def prepare(root,pilot,cache,exclude=None,fetch=False):
    mod,old=load_pilot(pilot)
    bank=[x for ds in TASKS for x in mod.records(ds,cache,fetch)]
    check(collections.Counter(r["dataset"] for r in bank)=={"MT":80,"GSM":1047,"HE":164},"pinned input count")
    denied=read(exclude) if exclude else {}
    oldhashes={normalized([json.loads(s)["question"]]) for s in
               (cache/mod.SOURCES["GSM"][0]).read_text(encoding="utf-8").splitlines()[:272]}
    dev,test=choose(bank,old,denied,oldhashes)
    info=dict(base=PILOT,origin=ORIGIN,sources=mod.SOURCES,arms=ROLES,seed=SEED,counts=PHYSICAL,
              excluded_sha256=sha(dump(denied)),exclusions=len(denied),first_gsm_excluded=272,
              selector="max pooled native decode total_tokens / total_seconds, exact tie => smaller k",
              interval="P2 fixed k, prompt/dialogue bootstrap by GPU and MT category, 10000, PCG64(446)")
    for stage,chosen,d in [("P1",dev,phase_dir(root,"P1")),("P2",test,root/"reserve")]:
        verify_panel(chosen,stage)
        public,private=panel_bytes(chosen)
        if stage=="P1":
            check(sha(public)==PANEL,"wrong developer split")
        put(d/"selection.csv",public)
        put(d/"private/messages.jsonl",private)
        info[stage]=dict(selection_sha256=sha(public),inputs_sha256=sha(private))
    put(root/"design.json",info)
    return write_queue(root,"P1")

def validate_run(d,stage):
    root=d.parent
    q=read(d/"queue.json")
    check(d==phase_dir(root,stage) and q["phase"]==stage and q["base"]==PILOT,"invalid stage or origin")
    sig=filehash(d/"protocol.json")
    protocol=read(d/"protocol.json")
    check(protocol["run_id"]==d.name and protocol["inputs"]==q,"protocol mismatch")
    check(q["design_sha256"]==filehash(root/"design.json"),"design mismatch")
    design=read(root/"design.json")
    for f,key in (("selection.csv","selection_sha256"),("private/messages.jsonl","inputs_sha256")):
        check(filehash(d/f)==q[key]==design[stage][key],"split changed")
    if stage=="P1":
        check(q["selection_sha256"]==PANEL and q["fixed_depth"] is None,"developer or depth violation")
    else:
        lock=read(root/"fixed.lock.json")
        check(q["lock_sha256"]==filehash(root/"fixed.lock.json") and lock["k"]==q["fixed_depth"],"depth lock changed")
        verify_lock(root)
    p=csvread(d/"selection.csv")
    jobs=schedule(p,stage,q["fixed_depth"])
    check(q["jobs_sha256"]==filehash(d/"jobs.csv")==sha(csvbytes(jobs)),"bad queue")
    proof=read(d/"audit_raw.json")
    check(proof["run_id"]==d.name and proof["protocol"]==sig and
          proof["physical"]==len(jobs)==q["physical"] and all(proof[k] is True for k in
          ("a1_ok","identity_ok","timing_ok","policy_ok","coverage_ok","graph_ok")),"failed raw audit")
    check(proof["counts"]["A1"]==len(jobs)//len(ROLES[stage]) and
          proof["counts"]["second_turn"]==SIZES[stage][0]*len(MODELS)*len(ROLES[stage]),"audit counts")
    for g in (0,1):
        f=f"gpu{g}.csv"
        check(filehash(d/f)==proof["sha256"][f],"receipt digest changed")
    records=csvread(d/"gpu0.csv")+csvread(d/"gpu1.csv")
    check(len(records)==len(jobs)==len({r["raw_sha"] for r in records}),"incomplete or reused receipts")
    seen={}
    meta={x["unit"]:x for x in p}
    for j,r in zip(jobs,records,strict=True):
        name=r["job_id"]
        check(all(str(v)==r[k] for k,v in j.items()),"assignment mismatch "+name)
        check(r["protocol"]==sig and r["run_id"]==d.name and r["fresh"]==r["ids_equal"]=="1","bad identity "+name)
        check(all(digest(r[k]) for k in ("input_sha256","output_sha256","raw_sha")),"bad hash "+name)
        n,f,y=map(int,[r["output_tokens"],r["first_tokens"],r["decode_tokens"]])
        s,t,b=map(float,[r["seconds"],r["ttft"],r["decode_seconds"]])
        check(int(r["input_tokens"])>0 and 1<=n<=1024 and f==1 and y==n-1 and
              (r["stop"]=="stop" or r["stop"]=="length" and n==1024),"tokens "+name)
        check(all(math.isfinite(v) for v in (s,t,b)) and s>=t>0 and b>=0 and (b>0 or y==0)
              and abs(s-t-b)<1e-6,"bad clock "+name)
        m,u,v,arm=r["model"],r["unit"],int(r["turn"]),r["method"]
        role="BestFixed" if stage=="P2" and arm in FIXED else arm
        key=m,u,v,role
        check(key not in seen,"duplicate cell "+name)
        seen[key]=r
        ref=seen[m,u,v,"ar"]
        check(all(r[k]==ref[k] for k in ("input_tokens","input_sha256","output_tokens","output_sha256","stop","gpu","history_sha256")),"pair mismatch "+name)
        check(r["history_sha256"]==("" if v==1 else seen[m,u,1,"ar"]["output_sha256"]),"MT history mismatch "+name)
        if arm!="ar":
            h=list(map(int,r["depth_hist"].split()))
            z=int(r["rounds"])
            check(len(h)==15 and min(h)>=0 and sum(h)==z and sum(i*count for i,count in enumerate(h,1))==int(r["proposed"])
                  and int(r["verify_count"])==z+int(r["non_emitting"]) and digest(r["rounds_sha256"]),"round audit "+name)
            if arm in FIXED:
                check(h[int(arm[5:])-1]==z and int(r["decisions"])==0,"fixed path "+name)
    return q,seen,meta

def make_choice(idx):
    out={}
    rows=[]
    for m in MODELS:
        out[m]={}
        for ds in TASKS:
            ranked=[]
            for k,arm in enumerate(FIXED,1):
                group=[r for (model,_,_,role),r in idx.items() if model==m and r["dataset"]==ds and role==arm]
                check(len(group)==32 and collections.Counter(x["gpu"] for x in group)=={"0":16,"1":16},"fixed support")
                n=sum(int(r["decode_tokens"]) for r in group)
                sec=math.fsum(float(r["decode_seconds"]) for r in group)
                check(n>0 and sec>0,"empty selection cell")
                ranked.append(dict(model=m,dataset=ds,k=k,tokens=n,decode_seconds=sec,decode_tps=n/sec))
            check(len({r["tokens"] for r in ranked})==1,"different outputs for fixed depths")
            ranked.sort(key=lambda r:(-r["decode_tps"],r["k"]))
            out[m][ds]=ranked[0]["k"]
            rows.extend(dict(x,rank=i) for i,x in enumerate(ranked,1))
    return out,rows

def independent_ok(d):
    proof=read(d/"independent.json")
    check(proof["run_id"]==d.name and proof["stats_match"] is True,"missing independent replication")
    return proof

def verify_lock(root):
    lock=read(root/"fixed.lock.json")
    validate_depths(lock["k"])
    check(lock["design"]==filehash(root/"design.json"),"changed design")
    for f,h in lock["files"].items():
        check(filehash(phase_dir(root,"P1")/f)==h,"P1 artifact changed "+f)
    return lock

def handover(root):
    d=phase_dir(root,"P1")
    _,idx,_=validate_run(d,"P1")
    ks,ranking=make_choice(idx)
    check(read(d/"stats/selected.json")==ks and filehash(d/"stats/depth.csv")==sha(csvbytes(ranking)),"selection artifacts disagree")
    check(independent_ok(d)["k"]==ks,"independent k mismatch")
    docs=("protocol.json","jobs.csv","selection.csv","queue.json","gpu0.csv","gpu1.csv",
          "audit_raw.json","independent.json","stats/selected.json","stats/depth.csv","stats/rates.csv")
    put(root/"fixed.lock.json",dict(k=ks,design=filehash(root/"design.json"),run_id=d.name,
                                   files={f:filehash(d/f) for f in docs}))
    verify_lock(root)
    rows=csvread(root/"reserve/selection.csv")
    old=csvread(d/"selection.csv")
    for field in ("unit","prompt_hash"):
        check({r[field] for r in old}.isdisjoint({r[field] for r in rows}),"overlap: "+field)
    return write_queue(root,"P2",ks)

def cli():
    os.umask(0o077)
    ap=argparse.ArgumentParser(description=__doc__)
    sp=ap.add_subparsers(dest="mode",required=True)
    for mode in ("prepare","advance","verify"):
        s=sp.add_parser(mode)
        s.add_argument("--root",type=Path,required=True)
        if mode=="prepare":
            s.add_argument("--pilot",type=Path,required=True)
            s.add_argument("--cache",type=Path,required=True)
            s.add_argument("--exclude",type=Path)
            s.add_argument("--fetch",action="store_true")
    a=ap.parse_args()
    root=a.root.resolve()
    if a.mode=="prepare":
        print(prepare(root,a.pilot,a.cache,a.exclude,a.fetch))
    elif a.mode=="advance":
        print(handover(root))
        print(json.dumps(verify_lock(root)["k"],sort_keys=True))
    else:
        for phase in ("P1","P2"):
            d=phase_dir(root,phase)
            validate_run(d,phase)
            independent_ok(d)
        print("Verified queues, fixed lock, receipts and independent audit flags for 9408 timed requests.")

if __name__=="__main__":
    cli()
