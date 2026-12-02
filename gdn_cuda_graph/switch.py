"""Switch or resume the GDN formal queue at a durable sample boundary."""
import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

ROOT=Path.cwd()
HERE=Path(__file__).resolve().parent
BASE=ROOT/"run/gdn_sglang"
OLD=BASE/"continuation_20261129"
FORMAL=BASE/"endpoints/formal"
QUAL=ROOT/"run/gdn_cuda_graph/qualification"
STATUS=ROOT/"run/gdn_cuda_graph/handover"


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile("w",dir=path.parent,delete=False) as f:
        json.dump(data,f,sort_keys=True)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name,path)


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())


def try_lock(fd):
    try:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        return False


def held(path):
    if not path.exists():
        return False
    with path.open("rb") as f:
        return not try_lock(f)


def failures():
    items={}
    for receipt in sorted((OLD/"failures").glob("*.json")):
        rec=read(receipt)
        unit=FORMAL/rec["unit"]
        assert rec["status"]=="nonfinite_logits_unscored" and rec["start_sha256"]==sha(unit/"start.json")
        assert rec["backend"]==read(unit/"start.json")["runtime"]["backend_id"] and rec["log_sha256"]==sha(ROOT/rec["log"])
        assert not (unit/"validated.json").exists() and not (unit/"score.json").exists()
        items[unit]=rec
    return items


def drain(gpu,units):
    while not try_lock(gpu):
        current=[p for p in units if (p/"start.json").is_file() and held(p/"worker.lock")]
        if not current:
            time.sleep(0.5)
            continue
        assert len(current)==1
        unit=current[0]
        retained=failures()
        later=[p for p in units[units.index(unit)+1:] if not (p/"validated.json").exists() and p not in retained]
        if not later:
            fcntl.flock(gpu,fcntl.LOCK_EX)
            break
        nxt=later[0]
        nxt.mkdir(parents=True,exist_ok=True)
        with (nxt/"worker.lock").open("a+") as fence:
            if not try_lock(fence) or (nxt/"start.json").exists():
                time.sleep(0.5)
                continue
            save(STATUS/"draining.json",dict(utc=utc(),current=str(unit.relative_to(FORMAL)),next=str(nxt.relative_to(FORMAL)),
                 start_sha256=sha(unit/"start.json")))
            fcntl.flock(gpu,fcntl.LOCK_EX)
            assert not (nxt/"start.json").exists()
            break
    done,failed=verify_units(units)
    save(STATUS/"acquired.json",dict(utc=utc(),scored=done,retained_failures=len(failed)))


def verify_units(units):
    failed=failures()
    assert set(failed)<=set(units)
    done=0
    for p in units:
        assert not held(p/"worker.lock")
        if not (p/"start.json").exists():
            assert not any((p/name).exists() for name in ("progress.json","result.json","validated.json","score.json")),p
        elif p not in failed:
            assert read(p/"validated.json")["sha256"]==read(p/"score.json")["result_sha256"]==sha(p/"result.json"),p
            done+=1
    return done,failed


def preclaim_capacity(log,required):
    message=log.read_text(errors="replace")
    match=re.search(r"^WARNING:root:max_total_tokens=(\d+) is larger than the profiled value (\d+)\. Use the profiled value instead\.$",message,re.M)
    if not match:
        return None
    requested,available=map(int,match.groups())
    if (available<required<=requested and f"max_total_num_tokens={available}" in message.splitlines()
            and 'assert runner.max_total_num_tokens>=max(' in message
            and re.search(r"^(?:\[rank0\]: )?AssertionError$",message,re.M)):
        return dict(requested=requested,available=available,required=required)
    return None


def worker(action,args,gpu):
    wrapper=ROOT/"gdn_sglang.sh"
    env,marker,_=wrapper.read_text().partition('if [[ "$1" == hf-bench ]]')
    assert marker
    command=["bash","-c",env+'export PYTHONPATH="$PYTHONPATH:$PWD"\nexec "$py" -u -B "$@"',
             str(wrapper),str(HERE/"gdn_sglang_graph.py"),action,*args]
    log=STATUS/(action+"-"+str(time.time_ns())+".log")
    with log.open("x") as f, subprocess.Popen(command,stdout=f,stderr=subprocess.STDOUT,pass_fds=(gpu.fileno(),)) as p:
        tick=(Path("/proc")/str(p.pid)/"stat").read_text().rsplit(")",1)[1].split()[19]
        save(STATUS/"worker.json",dict(utc=utc(),pid=p.pid,ticks=tick,action=action,args=args,log=str(log)))
        rc=p.wait()
    save(STATUS/(action+"_exit.json"),dict(utc=utc(),pid=p.pid,ticks=tick,returncode=rc,log=str(log)))
    return rc,log


def main(resume=False):
    assert HERE==ROOT/"gdn_cuda_graph"
    STATUS.mkdir(parents=True,exist_ok=True)
    plan=read(BASE/"endpoint_protocol.json")
    old=read(BASE/"qualification/qualified.json")
    assert old["backend_id"]==read(BASE/"qualification/sglang_speed.json")["runtime"]["backend_id"]
    spec=importlib.util.spec_from_file_location("gdn_continuation",OLD/"continue_formal.py")
    cont=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cont)
    assert cont.BACKEND==old["backend_id"] and sha(BASE/"endpoint_protocol.json")==cont.PROTOCOL
    units=[FORMAL/q/str(seed)/label for seed in plan["historical_seeds"] for q in plan["cases"] for label in plan["formal_methods"]]
    required=max(len(case["ids"])+case["cap"] for case in plan["cases"].values())
    with (STATUS/"manager.lock").open("a+") as manager, (ROOT/"run/gdn.gpu.lock").open("a+") as gpu:
        if not try_lock(manager):
            raise RuntimeError("GDN CUDA Graph controller already present")
        if resume:
            if not try_lock(gpu):
                raise RuntimeError("GDN GPU lock is held")
            done,failed=verify_units(units)
            admission=read(STATUS/"qualified.json")
            assert admission["admission"]==sha(QUAL/"qualified.json") and admission["smoke"]==sha(QUAL/"smoke.json")
            assert sha(ROOT/"run/gdn/fit/masks_frozen.json")==plan["frozen_masks"]
            if (STATUS/"finished.json").exists():
                assert done+len(failed)==len(units)
                return
            print("Resuming admitted GDN panel:",done,"scored,",len(failed),"retained numeric failures",flush=True)
        else:
            drain(gpu,units)
            while True:
                revision=tuple(sha(HERE/f) for f in ("gdn_graph.py","gdn_sglang_graph.py"))
                if worker("qualify",[],gpu)[0]==0 and worker("smoke",[],gpu)[0]==0:
                    break
                save(STATUS/"qualification_incident.json",dict(utc=utc(),revision=revision))
                while revision==tuple(sha(HERE/f) for f in ("gdn_graph.py","gdn_sglang_graph.py")):
                    time.sleep(2)
        cert=read(QUAL/"qualified.json")
        assert cert["parent_backend_id"]==old["backend_id"] and cert["protocol_sha256"]==cont.PROTOCOL
        if not resume:
            save(STATUS/"qualified.json",dict(utc=utc(),admission=sha(QUAL/"qualified.json"),smoke=sha(QUAL/"smoke.json")))
        cont.BACKEND=cert["backend_id"]
        failed=set(failures())
        for seed in plan["historical_seeds"]:
            while True:
                pending=cont.next_batch(plan,seed,failed)
                if pending is None:
                    break
                questions,labels=pending
                group=[FORMAL/q/str(seed)/label for q in questions for label in labels]
                assert all(not (p/"start.json").exists() for p in group)
                args=["--seeds",str(seed),"--questions",*[str(int(q.rsplit("_",1)[1])) for q in questions],"--methods",*labels]
                rc,log=worker("formal",args,gpu)
                if rc==0:
                    assert all((p/"validated.json").exists() and (p/"score.json").exists() for p in group)
                else:
                    if rc==1 and not any((p/"start.json").exists() for p in group):
                        capacity=preclaim_capacity(log,required)
                        if capacity:
                            save(STATUS/"capacity_waits"/(log.stem+".json"),dict(utc=utc(),log=str(log),returncode=rc,**capacity))
                            print("GPU token capacity below protocol floor before any sample started:",capacity,flush=True)
                            time.sleep(300)
                            continue
                    label,_=cont.invalid_logits(log)
                    broken=[p for p in group if p.name==label and (p/"start.json").exists() and not (p/"validated.json").exists()]
                    assert len(broken)==1
                    cont.record_failure(broken[0],log,rc,failed)
        assert sum((p/"validated.json").is_file() for p in units)+len(failed)==len(units)
        subprocess.run(["bash","run.sh","gdn","score","--sglang"],check=True)
        subprocess.run(["bash","gdn_sglang.sh","readouts"],check=True,pass_fds=(gpu.fileno(),))
        cpu="/srv/recurrent-assets/.conda/envs/ling-sglang-aime26/bin/python"
        subprocess.run([cpu,"-B",str(ROOT/"gdn_sglang_summary.py")],env=dict(os.environ,CUDA_VISIBLE_DEVICES=""),check=True)
        save(STATUS/"finished.json",dict(utc=utc(),attempted=len(units),scored=len(units)-len(failed),retained_failures=len(failed)))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume",action="store_true",help="Reuse the admitted backend and continue unstarted samples on the idle GDN GPU")
    main(parser.parse_args().resume)
