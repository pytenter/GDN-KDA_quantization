"""Return admitted GDN trials over the established transport, score on Ling, and index by real GPU."""
import array
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from prepare import B, GPROTO, R, read, sha, write

L=B/"run/fleet_swap_20261202"
BASE=B/"run/gdn_sglang"
Z=Path("/srv/recurrent-rental/kda-176k-20261201")
OUT=Z/"transport/out/fleet-swap/gdn"
REMOTE="kda-rental.example.invalid:"
SSH=B/"run/kda_rental_20261201/transport_keys/ssh-transfer"
FILES=("start.json","result.json","validated.json","score.json")
SLOTS=("slot0","slot1")


def atomic(p,data):
    p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_name(p.name+".tmp")
    t.write_text(json.dumps(data,sort_keys=True)+"\n")
    t.replace(p)


def link(src,dst):
    dst.parent.mkdir(parents=True,exist_ok=True)
    if not dst.exists():
        os.link(src,dst)
    elif not os.path.samefile(src,dst):
        assert sha(src)==sha(dst),dst


def rsync(src,dst):
    return subprocess.call(["rsync","-rt","--delay-updates","--timeout=180","-e",str(SSH),str(src),str(dst)])==0


def export():
    OUT.mkdir(parents=True,exist_ok=True)
    plan=read(R/"fleet-assignment.json")["models"]["gdn"]
    while True:
        all_done=True
        for slot in SLOTS:
            dest=OUT/slot
            root=R/slot
            ops=R/"devices"/slot
            dest.mkdir(exist_ok=True)
            if (ops/"admission.json").exists() and not (dest/"admission.json").is_file():
                link(root/"deployment.json",dest/"deployment.json")
                for route,folder,names in (("graph","gdn_cuda_graph",("runtime","qualified","smoke","speed","replay")),
                        ("eager","gdn_sglang",("qualified","sglang_speed","kernel_cuda","actual_layer_checks"))):
                    for n in names:
                        link(root/"run"/folder/"qualification"/(n+".json"),dest/route/(n+".json"))
                    for m in plan["methods"]:
                        src=root/"run"/folder/"endpoints/smoke/aime26_01/1"/m
                        for n in ("result.json","validated.json"):
                            link(src/n,dest/route/"smoke"/m/n)
                link(ops/"admission.json",dest/"admission.json")
            active=[]
            for q,seed in plan["pairs"][slot]:
                for m in plan["methods"]:
                    rel=Path(f"aime26_{q:02}")/str(seed)/m
                    case=root/"run/gdn_sglang/endpoints/formal"/rel
                    published=dest/"formal"/rel
                    if not (published/"score.json").exists() and all((case/f).exists() for f in FILES):
                        assert read(case/"validated.json")["sha256"]==read(case/"score.json")["result_sha256"]==sha(case/"result.json")
                        for f in (*FILES[:-1],"progress.json","score.json"):
                            if (case/f).exists():link(case/f,published/f)
                    elif (case/"start.json").exists() and not (case/"validated.json").exists():
                        r=root/"run/gdn_sglang/continuation_20261129/failures"/(f"aime26_{q:02}_s{seed}_{m}.json")
                        if r.exists():
                            proof=read(r)
                            prefix=dest/"failed"/rel
                            link(case/"start.json",prefix/"start.json")
                            if (case/"progress.json").exists():link(case/"progress.json",prefix/"progress.json")
                            link(root/proof["log"],prefix/"worker.log")
                            link(r,prefix/"failure.json")
                        else:
                            progress=case/"progress.json"
                            active.append(dict(question=q,seed=seed,method=m,progress=read(progress) if progress.exists() else {}))
            current=ops/"current.json"
            if current.is_file():
                atomic(dest/"live.json",dict(status=read(current),active=active,utc=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())))
            if (ops/"finished.json").is_file():
                link(ops/"finished.json",dest/"finished.json")
            else:
                all_done=False
        if all_done:
            return
        time.sleep(12)


def qualify(slot,root,plan):
    p=root/slot
    admission,dep=read(p/"admission.json"),read(p/"deployment.json")
    rt=read(p/"graph/runtime.json")
    qual=read(p/"graph/qualified.json")
    assert admission["qualification_sha256"]==sha(p/"graph/qualified.json")
    assert admission["runtime_sha256"]==qual["runtime_sha256"]==sha(p/"graph/runtime.json")
    assert admission["smoke_sha256"]==sha(p/"graph/smoke.json")
    assert rt["gpu"]==admission["uuid"]==dep["uuid"]==plan["devices"][slot]
    assert rt["backend_id"]==admission["backend_id"]==qual["backend_id"] and rt["protocol_sha256"]==GPROTO
    orig=read(B/"run/gdn_cuda_graph/qualification/runtime.json")
    for key in ("torch","sglang","checkpoint","config_sha256","weight_index_sha256","masks_sha256","sampler_sha256","graph_mode","graph_batch_size"):
        assert rt[key]==orig[key],key
    assert rt["args"][:-1]==orig["args"][:-1] and rt["args"][-2]=="--port"
    assert rt["actual_max_tokens"]>=max(len(c["ids"])+c["cap"] for c in read(BASE/"endpoint_protocol.json")["cases"].values())
    for n in ("gdn_fast_state.py","gdn_real_audit.py","mixed.py","plans.py","generate.py","gdn_speed_fixture.py","gdn_backend.py"):
        assert rt["source_sha256"][n]==orig["source_sha256"][n],n
    for n,h in orig["graph_sources"].items():
        if n!="gdn_sglang_graph.py": assert rt["graph_sources"][n]==h,n
    assert rt["source_sha256"]["gdn_sglang_graph.py"]==dep["files"]["gdn_cuda_graph/gdn_sglang_graph.py"]
    for name,change in dep["changed"].items():
        assert name in {"gdn_kernel_check.py","gdn_sglang.py","gdn_cuda_graph/gdn_sglang_graph.py","gdn_sglang.sh","score.py","run.sh"}
        assert sha(B/name)==change["old"] and dep["files"][name]==change["new"]
    eq=read(p/"eager/qualified.json")
    assert sha(p/"eager/sglang_speed.json")==eq["benchmark_sha256"]
    assert sha(p/"eager/kernel_cuda.json")==eq["codec_sha256"] and sha(p/"eager/actual_layer_checks.json")==eq["actual_layers_sha256"]
    assert rt["parent_backend_id"]==qual["parent_backend_id"]==eq["backend_id"]
    assert all(sha(p/"graph"/(n+".json"))==qual[n+"_sha256"] for n in ("runtime","replay","speed"))
    old_replay=read(B/"run/gdn_cuda_graph/qualification/replay.json")
    new_replay=read(p/"graph/replay.json")
    assert set(old_replay)==set(new_replay)
    matched={}
    for k,v in new_replay.items():
        old=old_replay[k]
        assert v["exact"] and v["ids_sha256"]==old["ids_sha256"] and len(v["positions"])==len(old["positions"])==v["steps"]+1
        matched[k]=dict(positions=len(v["positions"]),logit_hash_equal=sum(a["logits"]==b["logits"] for a,b in zip(v["positions"],old["positions"])),
                        sampled_equal=sum(a["sampled"]==b["sampled"] for a,b in zip(v["positions"],old["positions"])))
    for m,row in read(p/"graph/smoke.json").items():
        graph=p/"graph/smoke"/m
        eager=p/"eager/smoke"/m
        assert sha(graph/"result.json")==read(graph/"validated.json")["sha256"]==row["sha256"]
        assert sha(eager/"result.json")==read(eager/"validated.json")["sha256"]==row["eager_sha256"]
        assert read(graph/"result.json")["output_ids"]==read(eager/"result.json")["output_ids"]
    assert set(read(p/"graph/smoke.json"))==set(plan["methods"])
    write(L/"gdn-admissions"/(slot+".json"),dict(runtime_sha256=sha(p/"graph/runtime.json"),backend_id=rt["backend_id"],
          device=rt["gpu"],cross_4090_matched_tokens=matched,admission_sha256=sha(p/"admission.json")))
    return rt


def transfer_trial(src,rel,rt,case):
    dest=BASE/"endpoints/formal"/rel
    ident=read(src/"start.json")
    result=read(src/"result.json")
    val,sc=read(src/"validated.json"),read(src/"score.json")
    q,seed,m=rel.parts
    assert (result["model"],result["scope"],result["question"],result["seed"],result["method"],result["runtime"])==("gdn","formal",q,int(seed),m,rt)
    assert all(result[k]==v for k,v in ident.items() if k!="start_utc")
    assert val["sha256"]==sc["result_sha256"]==sha(src/"result.json")
    assert val["protocol_sha256"]==result["protocol_sha256"]==GPROTO
    assert result["prompt_sha256_int64le"]==case["prompt_sha"] and result["prompt_count"]==len(case["ids"]) and result["cap"]==case["cap"]
    ids=result["output_ids"]
    assert 0<len(ids)<=result["cap"] and len(ids)==result["writes_per_layer"]==result["next_reads_per_layer"]+1
    assert not any(v in result["stop_ids"] for v in ids[:-1])
    assert result["end"]==("eos" if ids[-1] in result["stop_ids"] else "length")
    assert result["end"]=="eos" or len(ids)==result["cap"]
    assert sys.byteorder=="little" and hashlib.sha256(array.array("q",ids).tobytes()).hexdigest()==result["token_sha256_int64le"]
    if (dest/"fleet-provenance.json").exists():
        assert read(dest/"fleet-provenance.json")["result_sha256"]==val["sha256"]==sha(dest/"result.json")
        assert sha(dest/"score.json")==sha(src/"score.json")
        return
    dest.mkdir(parents=True,exist_ok=True)
    with (dest/"worker.lock").open("a+") as lock, tempfile.TemporaryDirectory(dir=L) as tmp:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        d=Path(tmp)
        for n in FILES[:-1]:link(src/n,d/n)
        subprocess.run(["bash",str(B/"run.sh"),"gdn","score","--sglang","--record",str(d/"validated.json")],
                       check=True,cwd=B,env=dict(os.environ,CUDA_VISIBLE_DEVICES=""))
        assert sha(d/"score.json")==sha(src/"score.json")
        for n in (*FILES[:-1],"progress.json","score.json"):
            file=(d if n=="score.json" else src)/n
            if file.is_file():link(file,dest/n)
        write(dest/"fleet-provenance.json",dict(uuid=rt["gpu"],backend_id=rt["backend_id"],result_sha256=val["sha256"],
              independent_cpu_score_sha256=sha(d/"score.json"),source_protocol_sha256=GPROTO))


def transfer_failure(src,rel,rt):
    rec=read(src/"failure.json")
    case=BASE/"endpoints/formal"/rel
    assert not (case/"validated.json").exists() and not (case/"score.json").exists()
    assert rec["status"]=="nonfinite_logits_unscored" and rec["unit"]==str(rel) and rec["backend"]==rt["backend_id"]
    assert rec["start_sha256"]==sha(src/"start.json") and read(src/"start.json")["runtime"]==rt
    assert rec["observed_returncode"]!=0 and rec["log_sha256"]==sha(src/"worker.log")
    for n in ("start.json","progress.json"):
        if (src/n).exists():link(src/n,case/n)
    rec["log"]=str((src/"worker.log").relative_to(B))
    q,sd,m=rel.parts
    write(BASE/"continuation_20261129/failures"/f"{q}_s{sd}_{m}.json",rec)


def collect():
    inc=L/"incoming-gdn"
    inc.mkdir(parents=True,exist_ok=True)
    pfile=L/"assignment.json"
    plan=read(pfile)["models"]["gdn"]
    protocol=read(BASE/"endpoint_protocol.json")
    runtime={}
    seen=set()
    permitted=set()
    while True:
        if not rsync(REMOTE+"out/fleet-swap/gdn/",str(inc)+"/"):
            time.sleep(20)
            continue
        drained=(L/"drain/gdn/complete.json").exists()
        for slot in SLOTS:
            folder=inc/slot
            if not (folder/"admission.json").exists():continue
            if slot not in runtime:
                runtime[slot]=qualify(slot,inc,plan)
            if not drained:continue
            if slot not in permitted:
                dest=L/"gdn-permits"/(slot+".json")
                write(dest,dict(assignment_sha256=sha(pfile),runtime_sha256=sha(folder/"graph/runtime.json"),
                      previous_4090_drain_sha256=sha(L/"drain/gdn/complete.json")))
                if not rsync(str(dest.parent)+"/",REMOTE+"control/fleet-swap/gdn-permits/"):continue
                permitted.add(slot)
            for q,seed in plan["pairs"][slot]:
                for m in plan["methods"]:
                    rel=Path(f"aime26_{q:02}")/str(seed)/m
                    if rel in seen:continue
                    sr=folder/"formal"/rel
                    fl=folder/"failed"/rel
                    if all((sr/n).exists() for n in FILES):
                        transfer_trial(sr,rel,runtime[slot],protocol["cases"][rel.parts[0]])
                    elif (fl/"failure.json").is_file():
                        transfer_failure(fl,rel,runtime[slot])
                    else:continue
                    seen.add(rel)
        if all((inc/s/"finished.json").is_file() for s in SLOTS) and len(seen)==sum(len(p) for p in plan["pairs"].values())*len(plan["methods"]):
            write(L/"gdn-return-complete.json",dict(new_terminal=len(seen),assignment_sha256=sha(pfile),
                  admissions={s:sha(L/"gdn-admissions"/(s+".json")) for s in SLOTS}))
            return
        time.sleep(12)


if __name__=="__main__":
    action=sys.argv[1]
    root=R if action=="export" else L
    with (root/("gdn-"+action+".lock")).open("a+") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        {"collect":collect,"export":export}[action]()

