"""GPU owner for the post-cutover placement, with durable per-question process exits."""
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from prepare import B, K0, LEG, R, GPROTO, KPROTO, read, sha, verify_deployed, write
from host55 import DEVICES, ROOT55, owners

HERE=Path(__file__).resolve().parent
L=B/"run/fleet_swap_20261202"
EXT=B/"cohorts/kda_176k_canonical60"
NEW=B/"cohorts/kda_176k_canonical60_fleet_20261202"
Z=Path("/srv/recurrent-rental/kda-176k-20261201")
KGRAPH=B/"run/kda_rental_20261201/kda_cuda_graph"


def stamp():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())


def replace(p, data):
    tmp=p.with_name(p.name+".tmp")
    tmp.write_text(json.dumps(data,sort_keys=True)+"\n")
    tmp.replace(p)


def wait_file(p):
    while not p.is_file():
        time.sleep(4)
    return read(p)


def run(slot):
    added=slot in DEVICES
    kda=added or slot in ("ling0","ling1")
    ops=(ROOT55/"ops" if added else L if kda else R)/"devices"/slot
    ops.mkdir(parents=True,exist_ok=True)
    if added:
        config=read(ROOT55/"ops/placement.json")
        owners(config)
    else:
        config=read(L/"assignment.json" if kda else R/"fleet-assignment.json")["models"]["kda" if kda else "gdn"]
    gpu=config["devices"][slot]
    root=ROOT55/slot if added else (K0 if slot=="ling0" else LEG) if kda else R/slot
    output=ROOT55/"canonical60" if added else NEW
    graph_root=ROOT55/"graph" if added else KGRAPH
    gpu_path=ops/"gpu.lock" if added else (B/"run"/("gdn.gpu.lock" if slot=="ling0" else "kda.gpu.lock")) if kda else Z/slot/"slot.lock"
    with (ops/"manager.lock").open("a+") as manager, gpu_path.open("a+") as lease:
        fcntl.flock(manager,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (ops/"finished.json").is_file():
            return
        if slot=="ling1":
            wait_file(EXT/"ops/finished.json")
        elif slot=="ling0":
            wait_file(L/"drain/gdn/complete.json")
        elif not added:
            wait_file(R/"drain"/slot/"complete.json")
            wait_file(R/"weights-verified.json")
        if slot!="ling1":
            assert verify_deployed(root)["uuid"]==gpu
        env=dict(os.environ)
        if added or not kda:
            cache=(ROOT55 if added else Z)/"cache"/slot
            env.update(TRITON_CACHE_DIR=str(cache/"triton"), CUDA_CACHE_PATH=str(cache/"cuda"),
                       XDG_CACHE_HOME=str(cache),HF_HOME=str(cache/"hf"))
        wrapper=root/("kda_fused.sh" if kda else "gdn_sglang.sh")
        marker='if [[ "$1" == fixture ]]' if kda else 'if [[ "$1" == hf-bench ]]'
        prefix,sep,_=wrapper.read_text().partition(marker)
        assert sep and "export CUDA_VISIBLE_DEVICES="+gpu in prefix
        prefix+='export PYTHONPATH="$PYTHONPATH:$PWD"\nexec "$py" -u -B "$@"'
        def launch(label, cmd):
            name=label+"-"+str(time.time_ns())
            log=ops/(name+".log")
            with log.open("x") as stream, subprocess.Popen(cmd,cwd=root,env=env,stdout=stream,stderr=subprocess.STDOUT,
                                                          pass_fds=(lease.fileno(),)) as child:
                tick=(Path("/proc")/str(child.pid)/"stat").read_text().rsplit(")",1)[1].split()[19]
                status=dict(utc=stamp(),phase=label,uuid=gpu,manager=os.getpid(),worker=child.pid,tick=tick,argv=cmd[4:] if cmd[:2]==["bash","-c"] else cmd,log=str(log))
                replace(ops/"current.json",status)
                rc=child.wait()
            write(ops/(name+".exit.json"),dict(utc=stamp(),returncode=rc,**{k:v for k,v in status.items() if k!="utc"}))
            return rc,log
        def graph(file, *args):
            return ["bash","-c",prefix,str(wrapper),str(file),*map(str,args)]
        def wait_if_preclaim_capacity(log):
            trace=log.read_text(errors="replace")
            pool_error=("Loaded weights leave no GPU memory for the KV cache" in trace and
                        "_profile_available_bytes" in trace)
            capped=("is larger than the profiled value" in trace and "max_total_num_tokens" in trace and
                    "AssertionError" in trace)
            weight_oom=("OutOfMemoryError" in trace and "create_weights(" in trace and "load_model" in trace)
            if not (pool_error or capped or weight_oom):
                return False
            replace(ops/"current.json",dict(utc=stamp(),phase="waiting_for_full_context_memory",uuid=gpu,log=str(log)))
            time.sleep(90)
            if slot.startswith("ling"):
                stable=0
                while stable<5:
                    free=int(subprocess.check_output(["nvidia-smi","--id="+gpu,"--query-gpu=memory.free",
                             "--format=csv,noheader,nounits"],text=True))
                    stable=stable+1 if free>=21473 else 0
                    if stable==5:break
                    time.sleep(8)
            return True
        def stage(name,cmd,evidence):
            flag=ops/(name+".json")
            if flag.exists():
                assert all(sha(p)==read(flag)["files"][str(p)] for p in evidence)
                return
            while True:
                rc,log=launch(name,cmd)
                if rc==0:
                    break
                if not wait_if_preclaim_capacity(log):
                    raise RuntimeError(f"{name} exit {rc}: {log}")
            write(flag,dict(files={str(p):sha(p) for p in evidence},log=str(log),gpu=gpu))
        fcntl.flock(lease,fcntl.LOCK_EX)
        if kda:
            eager=root/"run/kda_fused/qualification"
            qual=root/"run/kda_cuda_graph/qualification"
            if added:
                stage("native-smoke", ["bash", str(root/"run.sh"), "kda", "generate", "--mode", "smoke"],
                      [root/"run/kda/endpoints/smoke/aime26_11/1"/m/"validated.json" for m in config["methods"]])
            if slot=="ling0" or added:
                for action,files in (("fixture",["fixture"]),("qualify",["qualified","token_replay","speed"]),("smoke",["free_smoke"])):
                    stage("eager-"+action,["bash",str(wrapper),action],[eager/(x+".json") for x in files])
                entry=HERE/"host55_graph_start.py" if added else graph_root/"graph_run.py"
                stage("graph-qualify",graph(entry,"qualify"),[qual/(x+".json") for x in ("qualified","runtime","speed","replay")])
                stage("graph-smoke",graph(entry,"smoke"),[qual/"smoke.json"])
        else:
            eq=root/"run/gdn_sglang/qualification"
            qual=root/"run/gdn_cuda_graph/qualification"
            ent=root/"gdn_cuda_graph/gdn_sglang_graph.py"
            stage("eager-fixture",["bash",str(wrapper),"fixture"],[eq/"kernel_cuda.json"])
            stage("eager-qualify",["bash",str(wrapper),"qualify"],[eq/(k+".json") for k in ("qualified","actual_layer_checks","sglang_speed")])
            smoke=root/"run/gdn_sglang/endpoints/smoke/aime26_01/1"
            stage("eager-smoke",["bash",str(wrapper),"smoke"],[smoke/m/"validated.json" for m in config["methods"]])
            stage("graph-qualify",graph(ent,"qualify"),[qual/(x+".json") for x in ("qualified","runtime","speed","replay")])
            stage("graph-smoke",graph(ent,"smoke"),[qual/"smoke.json"])
        fcntl.flock(lease,fcntl.LOCK_UN)
        rt=read(qual/"runtime.json")
        cert=read(qual/"qualified.json")
        assert rt["gpu"]==gpu and rt["backend_id"]==cert["backend_id"]
        for k in ("runtime","speed","replay"):
            assert sha(qual/(k+".json"))==cert[k+"_sha256"]
        assert set(read(qual/"smoke.json"))==set(config["methods"])
        assert cert["protocol_sha256"]==(KPROTO if kda else GPROTO)
        write(ops/"admission.json",dict(uuid=gpu,backend_id=rt["backend_id"],qualification_sha256=sha(qual/"qualified.json"),
              smoke_sha256=sha(qual/"smoke.json"),runtime_sha256=sha(qual/"runtime.json")))
        if not kda:
            permit=wait_file(Z/"transport/control/fleet-swap/gdn-permits"/(slot+".json"))
            assert permit["runtime_sha256"]==sha(qual/"runtime.json") and permit["assignment_sha256"]==sha(R/"fleet-assignment.json")
            file=root/"run/gdn_sglang/continuation_20261129/continue_formal.py"
            spec=importlib.util.spec_from_file_location("gdn_cont",file)
            cont=importlib.util.module_from_spec(spec)
            spec.loader.exec_module(cont)
            cont.BACKEND=rt["backend_id"]
            (cont.OUT/"failures").mkdir(parents=True,exist_ok=True)
        dispatched=[]
        for q,seed in config["pairs"][slot]:
            fcntl.flock(lease,fcntl.LOCK_EX)
            if kda and not added and (L/"host55/placement.json").exists():
                reassigned=read(L/"host55/placement.json")
                assert reassigned["parent_assignment_sha256"]==sha(L/"assignment.json")
                if (q,seed) in owners(reassigned):
                    fcntl.flock(lease,fcntl.LOCK_UN)
                    continue
            name=f"aime26_{q:02}"
            base=(output/"run/kda" if kda else root/"run/gdn_sglang")/"endpoints/formal"/name/str(seed)
            while True:
                missing=[]
                for m in config["methods"]:
                    unit=base/m
                    if (unit/"validated.json").exists():
                        if not (unit/"score.json").exists():
                            score_cmd=["bash",str((output if kda else root)/"run.sh"),"kda" if kda else "gdn","score","--record",str(unit/"validated.json")]
                            rc,log=launch("score-"+name,score_cmd)
                            if rc:raise RuntimeError(f"CPU score exit {rc}: {log}")
                        assert read(unit/"score.json")["result_sha256"]==read(unit/"validated.json")["sha256"]==sha(unit/"result.json")
                    elif not kda and (cont.OUT/"failures"/(name+"_s"+str(seed)+"_"+m+".json")).exists():
                        rec=read(cont.OUT/"failures"/(name+"_s"+str(seed)+"_"+m+".json"))
                        assert rec["start_sha256"]==sha(unit/"start.json") and rec["log_sha256"]==sha(root/rec["log"])
                    else:
                        assert not (unit/"start.json").exists(), f"existing unclosed claim at {unit}"
                        missing.append(m)
                if not missing:
                    break
                args=graph(HERE/"kda_worker.py",slot,q,seed) if kda else graph(ent,"formal","--questions",q,"--seeds",seed,"--methods",*missing)
                rc,log=launch(f"formal-{name}-s{seed}",args)
                if rc:
                    if not any((base/m/"start.json").exists() for m in missing) and wait_if_preclaim_capacity(log):
                        continue
                    if kda:
                        raise RuntimeError(f"KDA formal exit {rc}: {log}")
                    label,_=cont.invalid_logits(log)
                    assert label in missing
                    local=root/"run/gdn_sglang/continuation_20261129"/log.name
                    if not local.exists():
                        os.link(log,local)
                    cont.record_failure(base/label,local,rc,set())
            write(ops/(name+"-s"+str(seed)+".json"),dict(question=q,seed=seed,methods=config["methods"],uuid=gpu))
            dispatched.append([q,seed])
            fcntl.flock(lease,fcntl.LOCK_UN)
        write(ops/"finished.json",dict(utc=stamp(),gpu=gpu,question_seeds=dispatched,methods=config["methods"]))
        replace(ops/"current.json",dict(utc=stamp(),phase="complete",uuid=gpu))


if __name__=="__main__":
    slot=sys.argv[1]
    assert slot in ("slot0","slot1","ling0","ling1",*DEVICES)
    try:
        run(slot)
    except Exception:
        ops=(ROOT55/"ops" if slot in DEVICES else L if slot.startswith("ling") else R)/"devices"/slot
        if ops.is_dir():
            (ops/("incident-"+str(time.time_ns())+".txt")).write_text(traceback.format_exc())
        raise

