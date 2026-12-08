"""Serial PRO-6000 dispatch. A timing repeat is valid only with a closed worker
and all expected full-batch, Graph-backed result receipts."""
from argparse import ArgumentParser
from dataclasses import dataclass
from hashlib import sha256
import fcntl
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parents[1]
SCHEMA = "PRO-6000-serial-decode-v1"
BUDGETS = (1024,2048,4096,8192)
POINTS = (4,8,16,32,64,128,256)
MATRIX = ROOT / "results/attempts.jsonl"


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def publish_qualifications(path, updates):
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        previous=read(path) if path.is_file() else {}
        write(path,dict(previous,**updates))


@dataclass(frozen=True)
class Config:
    model: str
    precision: str
    strategy: str
    budget: int = 0
    context: str = "32K"

    @property
    def label(self):
        return f"{self.model}-{self.context}-{self.precision}-{self.strategy}-{self.budget}"


def plan_for(cfg, batch):
    if cfg.model == "gdn":
        book = read(BASE/"assets/prompts.json")
    else:
        book = read(ROOT/"inputs/ling_prompts.json")
    if cfg.context == "4096":
        groups = [book["ordered"][:batch]]
    else:
        cases = book["original16"]
        if batch <= len(cases):
            groups = [cases[start:start+batch] for start in range(0,len(cases),batch)]
        else:
            groups = [[cases[i % len(cases)] for i in range(batch)]]
    assert groups and all(len(group) == batch for group in groups)
    return groups


def qualify_ports(folder):
    """Test each prompt alone and in both orders of the true two-request batch."""
    found = []
    verification = []
    verify_backends = set()
    for batch, grouping in ((1,[[0],[1]]),(2,[[0,1],[1,0]])):
        path = folder/f"b{batch}"
        if not path.is_dir() or not (path/"exit.code").is_file():
            return None
        if (path/"exit.code").read_text().strip() != "0":
            return dict(pass_=False, failed=str(path))
        metadata=read(path/"manifest.json")
        verify_backends.add(metadata.get("target_attention_verify"))
        reference = []
        samples = []
        verify_samples = []
        for group_index, expected_rows in enumerate(grouping):
            row = read(path/f"m{group_index}.json")
            assert row["graph"]==row["steps"] and row["batch"]==batch and len(row["slots"])==batch
            assert all(len(ids) > 8 for ids in row["greedy_ids"].values())
            samples.append({rid.split("_",2)[-1]:ids for rid,ids in row["greedy_ids"].items()})
            checked=row.get("verify_state_commits")
            if checked and all(e["checked_physical_payload"] for e in checked):
                verify_samples.append({rid.split("_",2)[-1]:{entry["output_index"]:entry for entry in trace}
                                       for rid,trace in row["verify_trace"].items()})
            else:
                verify_samples.append({})
            if row["policy"]!="A":
                assert row["draft_graph"]=={"draft":row["steps"],"extend":row["steps"]}
                assert all(0<=n<=3*row["steps"] for n in row["accepted"].values())
            reference.append(dict(slots=row["slots"],ranges=[row["positions_at_start"],row["positions_at_end"]],
                                  graph=row["graph"],accepted=row["accepted"]))
        found.append((samples,reference))
        verification.append(verify_samples)
    solo = {case:tok for group in found[0][0] for case,tok in group.items()}
    differences = []
    near_ties = []
    matches = []
    for order, pair in enumerate(found[1][0]):
        assert pair.keys() == solo.keys()
        for case, sequence in pair.items():
            ref = solo[case]
            both = min(len(sequence),len(ref))
            difference = next((j for j in range(both) if sequence[j]!=ref[j]),None)
            if difference is not None:
                event=dict(case=case, order=order, first_diff=difference,
                           solo=ref[difference], pair=sequence[difference], shared_span=both)
                solo_trace=next((group[case] for group in verification[0] if case in group),{})
                batch_trace=verification[1][order].get(case,{})
                if difference in solo_trace and difference in batch_trace:
                    a,b=solo_trace[difference],batch_trace[difference]
                    scores=[dict(zip(v["greedy_target_top"],v["greedy_target_logit"])) for v in (a,b)]
                    winners=[ref[difference],sequence[difference]]
                    same_input=(a["target_input"],a["absolute_input_position"])==(b["target_input"],b["absolute_input_position"])
                    comparable=all(id_ in values for values in scores for id_ in winners)
                    if comparable and same_input:
                        gaps=[abs(values[winners[0]]-values[winners[1]]) for values in scores]
                        bound=2.0**(math.frexp(max(1.,*(abs(v) for values in scores for v in values.values())))[1]-8)
                        if max(gaps)<=bound:
                            near_ties.append(dict(event,logit_gaps=gaps,one_bf16_ulp=bound,
                                                  same_target_input=True,selected_prefix_commits_checked=True))
                            continue
                differences.append(event)
            else:
                matches.append(dict(case=case, order=order, shared_prefix=both))
    backend=next(iter(verify_backends)) if len(verify_backends)==1 else None
    return dict(pass_=not differences and len(verify_backends)==1, differences=differences, near_ties=near_ties, matches=matches,
                target_attention_verify=backend,
                solo_graph_and_slots=found[0][1], paired_graph_and_slots=found[1][1])


def disposition(folder, batch, steps, expected_groups):
    output = folder/"worker.log"
    code = (folder/"exit.code").read_text().strip() if (folder/"exit.code").is_file() else None
    if code == "0":
        results = [read(folder/f"m{j}.json") for j in range(expected_groups)]
        manifest = read(folder/"manifest.json")
        assert len(results)==len(manifest["groups"])==expected_groups
        assert all(r["graph"]==r["steps"]==steps and r["batch"]==batch for r in results)
        assert all(r["batch_hist"]=={str(batch):steps} and len(r["slots"])==batch for r in results)
        total = sum(r["total"] for r in results)
        elapsed = sum(r["elapsed"] for r in results)
        return dict(status="ok", total=total, elapsed=elapsed, tok_s=total/elapsed, graph_steps=steps*len(results),
                    peak_reserved_bytes=max(r["peak_reserved"] for r in results),
                    peak_allocated_bytes=max(r["peak_allocated"] for r in results),
                    source_manifest_sha256=sha256((folder/"manifest.json").read_bytes()).hexdigest(),
                    refresh_count=sum(len(events) for r in results for events in r.get("refreshes",{}).values()),
                    accepted=sum(sum(r["accepted"].values()) for r in results) if manifest["policy"]!="A" else None,
                    proposed=sum(r["proposed"] for r in results) if manifest["policy"]!="A" else None)
    if not output.is_file():
        return dict(status="failed", stage="preflight", owner_exit=code)
    log = output.read_text(errors="replace")
    if "CLOCK_START" in log:
        progress = "decode"
    elif "BEGIN 0 requests=" in log:
        progress = "prefill_or_admission"
    elif "Capture target" in log or "Capture draft" in log:
        progress = "graph_capture"
    elif "KV Cache is allocated" in log:
        progress = "warmup"
    elif "max_total_num_tokens" in log or "Load weight end" in log:
        progress = "pool_or_model_capacity"
    else:
        progress = "model_or_runtime_init"
    status="failed"
    if re.search(r"CUDA out of memory|torch\.OutOfMemoryError|CUDA_ERROR_OUT_OF_MEMORY",log,re.I):
        status="oom"
    elif re.search(r"Full-batch KV capacity rejected|Not enough (?:memory|GPU memory)|exceeds available|insufficient (?:device|GPU) memory",log,re.I):
        status="capacity_rejected"
    elif re.search(r"OutOfResources|too many resources requested for launch",log,re.I):
        status="kernel_resource_failed"
    return dict(status=status,stage=progress,owner_exit=code,
                tail="\n".join(log.splitlines()[-18:])[-4096:])


def run(cfg, batch, repeat, role):
    groups = plan_for(cfg,batch)
    steps = 64 if cfg.context=="4096" else 256
    point = f"{cfg.label}-b{batch}-r{repeat}"
    digest = sha256(json.dumps(dict(schema=SCHEMA,groups=groups,steps=steps,label=cfg.label,
                                     batch=batch,repeat=repeat),sort_keys=True).encode()).hexdigest()
    candidates = sorted((ROOT/"attempts").glob(point+"-*"))
    for folder in candidates:
        done=folder/"verified.json"
        if done.is_file():
            memo=read(done)
            if memo["plan_sha256"]==digest and memo["status"]=="ok":
                checked=disposition(folder,batch,steps,len(groups))
                assert checked["source_manifest_sha256"]==memo["source_manifest_sha256"]
                assert checked["total"]==memo["total"]
                return memo
    folder=ROOT/"attempts"/f"{point}-{time.time_ns()}"
    plan=ROOT/"results"/f"{point}.plan.json"
    write(plan,groups)
    command=["bash",str(ROOT/"source/point.sh"),cfg.model,cfg.precision,cfg.strategy,str(batch),
             "formal",str(steps),cfg.context,str(repeat),str(plan),str(folder),str(cfg.budget)]
    print("START",point,flush=True)
    started=time.time()
    owner=subprocess.run(command,cwd=ROOT,check=False)
    receipt=disposition(folder,batch,steps,len(groups))
    receipt.update(config=cfg.__dict__, batch=batch, repeat=repeat, steps=steps, path=str(folder),
                   plan_sha256=digest, owner_rc=owner.returncode, command=command, role=role,
                   start_unix=started,end_unix=time.time())
    if receipt["status"]=="ok":
        assert owner.returncode == 0
    write(folder/"verified.json",receipt)
    with MATRIX.open("a") as stream:
        stream.write(json.dumps(receipt, allow_nan=False)+"\n")
    print("DONE",point,receipt["status"],receipt.get("tok_s"),flush=True)
    return receipt


def load_allow(manifest, configs):
    data=read(manifest)
    allowed=[]
    for cfg in configs:
        cert=data.get(f"{cfg.model}/{cfg.precision}/{cfg.strategy}/{cfg.budget}",{})
        if cert.get("pass_") is not True:
            continue
        if cfg.model=="kda" and cfg.strategy!="A":
            binding=ROOT/"inputs/kda-verify-backend.json"
            if not binding.is_file() or cert.get("target_attention_verify")!=read(binding)["backend"]:
                continue
        allowed.append(cfg)
    return allowed


def baseline(model, credentials, batches):
    configs=[Config(model,p,s) for p in ("fp","lq") for s in ("A","B")]
    permitted=load_allow(credentials,configs)
    table(permitted,batches,"32K main A/B")


def table(configs, batches, label, stop_on_failure=True):
    configs=list(configs)
    viable=set(configs)
    for batch in batches:
        for repeat in range(1,4):
            order=configs if repeat%2 else configs[::-1]
            for cfg in order:
                if cfg not in viable:
                    continue
                result=run(cfg,batch,repeat,label)
                if stop_on_failure and result["status"]!="ok":
                    viable.discard(cfg)
    return viable


def main():
    parser=ArgumentParser()
    parser.add_argument("lane",choices=("kda4k","baseline","windows","main","qual-report"))
    parser.add_argument("--model",choices=("gdn","kda"))
    parser.add_argument("--budget",type=int,choices=BUDGETS)
    parser.add_argument("--batches",type=int,nargs="+",choices=POINTS)
    parser.add_argument("--qualifications",type=Path,default=ROOT/"results/qualifications.json")
    args=parser.parse_args()
    if args.lane=="qual-report":
        result={}
        for model in ("gdn","kda"):
            for policy,label in (("A","ar"),("B","nextn")):
                for precision in ("fp","lq"):
                    original=ROOT/"qualification"/f"{model}-{label}"
                    # Preserve legacy qualification folders and read their current
                    # b1/b2 evidence without moving any original files.
                    child=ROOT/"results"/"quals"/f"{model}-{precision}-{policy}"
                    child.mkdir(parents=True,exist_ok=True)
                    for batch in (1,2):
                        link=child/f"b{batch}"
                        initial=original/f"{precision}-b{batch}"
                        recovered = [d for d in sorted(original.glob(f"{precision}-b{batch}-recovered*"))
                                     if (d/"exit.code").is_file() and (d/"exit.code").read_text().strip()=="0"]
                        selected=recovered[-1] if recovered else initial
                        if not link.is_symlink() or link.readlink()!=selected:
                            link.unlink(missing_ok=True)
                            link.symlink_to(selected,target_is_directory=True)
                    check=qualify_ports(child)
                    if check:
                        result[f"{model}/{precision}/{policy}/0"]=check
        publish_qualifications(args.qualifications,result)
        print({key:row["pass_"] for key,row in result.items()},flush=True)
        return
    lock=(ROOT/"campaign.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX)
    if args.lane=="kda4k":
        configs=[Config("kda",p,"A",context="4096") for p in ("fp","lq")]
        checked=load_allow(args.qualifications,configs)
        table(checked,(32,128,256),"KDA 4K",stop_on_failure=False)
    elif args.lane=="baseline":
        assert args.model
        baseline(args.model,args.qualifications,args.batches or POINTS)
    elif args.lane=="windows":
        models=(args.model,) if args.model else ("gdn","kda")
        configs=[Config(m,"lq",s,k) for m in models for k in BUDGETS for s in ("C","D","F")]
        admitted=load_allow(args.qualifications,configs)
        if not admitted:
            print("No window configuration has qualified yet.",flush=True)
            return 3
        for batch in (16,8,4):
            if table(admitted,(batch,),"32K window sweep")==set(admitted):
                destination="window-common.json" if len(admitted)==len(configs) else "window-partial.json"
                write(ROOT/"results"/destination,dict(batch=batch,configs=[c.label for c in admitted],
                                                      missing=[c.label for c in configs if c not in admitted]))
                break
    elif args.lane=="main":
        assert args.budget
        chosen=read(ROOT/"inputs/dual4090-final-budget.json")
        assert chosen["completed_receipts"]==1600 and chosen["common_budget"]==args.budget
        models=(args.model,) if args.model else ("gdn","kda")
        configs=[Config(m,p,s,args.budget) for m in models for p in ("fp","lq") for s in ("C","D","F")]
        table(load_allow(args.qualifications,configs),POINTS,"32K selected-budget main")
    return 0


if __name__=="__main__":
    sys.exit(main())
