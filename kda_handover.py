"""Drain one original request at its natural boundary, verify on GPU1, then resume the same panel."""
import fcntl
from pathlib import Path
import os
import subprocess
import sys
import time
from study import ROOT,digest,read,save_json

BASE=ROOT/"run/kda"
DEST=ROOT/"run/kda_fused/handover"


def can_lock(fd):
    try:fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:return False
    return True


def request_is_held(unit):
    marker=unit/"worker.lock"
    if not marker.exists():return False
    with marker.open("a+") as fd:return not can_lock(fd)


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())


def command(*args):
    print(utc(),*args,flush=True)
    subprocess.run(args,cwd=ROOT,check=True)


def drain(gpu,units,*,expected_backend=None,status_dir=DEST):
    if can_lock(gpu):
        if any(request_is_held(u) for u in units):raise RuntimeError("Request held without the KDA GPU lock")
        return
    while True:
        held=[i for i,u in enumerate(units) if request_is_held(u)]
        if len(held)==0:
            if can_lock(gpu):return
            time.sleep(1)
            continue
        if len(held)!=1:raise RuntimeError(("Unexpected KDA request owners",held))
        i=held[0]
        origin=units[i]
        start=origin/"start.json"
        if not start.exists():
            time.sleep(1)
            continue
        info=read(start)
        if info["runtime"].get("backend_id")!=expected_backend:
            raise RuntimeError("Unexpected KDA backend at the request boundary")
        pending=[u for u in units[i+1:] if not (u/"validated.json").exists()]
        if not pending:
            fcntl.flock(gpu,fcntl.LOCK_EX)
            return
        target=pending[0];target.mkdir(exist_ok=True,parents=True)
        with (target/"worker.lock").open("a+") as fence:
            if not can_lock(fence) or (target/"start.json").exists():
                time.sleep(1)
                continue
            # The old worker completes and scores its current sample. Its next
            # nonblocking request claim will exit before it can start that job.
            record=dict(draining=str(origin.relative_to(BASE)),reserved_next=str(target.relative_to(BASE)),
                        start_sha256=digest(start),requested=utc())
            save_json(status_dir/"draining.json",record)
            fcntl.flock(gpu,fcntl.LOCK_EX)
            valid=read(origin/"validated.json")
            assert valid["sha256"]==digest(origin/"result.json")==read(origin/"score.json")["result_sha256"]
            assert not (target/"start.json").exists() and not request_is_held(origin)
            save_json(status_dir/"released.json",dict(**record,released=utc(),completed_sha256=valid["sha256"],
                     tokens=valid["token_count"],end=valid["finish"]))
            return


def main():
    DEST.mkdir(exist_ok=True,parents=True)
    if sys.argv[1:] not in ([],["--resume"]):raise ValueError(sys.argv)
    proto=read(BASE/"endpoint_protocol.json")
    # Use the exact historical launch ordering, including the q11 pilot.
    import ast
    tree=ast.parse((ROOT/"endpoint_protocol.py").read_text())
    formal=next(ast.literal_eval(node.value)["kda"] for node in tree.body if isinstance(node,ast.Assign)
                and any(isinstance(n,ast.Name) and n.id=="FORMAL" for n in node.targets))
    units=[BASE/"endpoints/formal"/q/"1"/label for q in proto["cases"] for label in formal]
    with (DEST/"driver.lock").open("a+") as owner,(ROOT/"run/kda.gpu.lock").open("a+") as gpu:
        if not can_lock(owner):raise RuntimeError("KDA continuation already active")
        marker=DEST/"continued.json"
        if marker.exists() and not sys.argv[1:]:raise RuntimeError("Use --resume for an existing continuation")
        drain(gpu,units)
        try:
            command("bash","kda_fused.sh","qualify")
            command("bash","kda_fused.sh","smoke")
        except (OSError,subprocess.CalledProcessError) as e:
            save_json(DEST/"qualification_failure.json",dict(utc=utc(),error=str(e),route="original SGLang",formal_switch=False))
            # The old worker released on a request boundary. Preserve its science
            # and continue every still-unscored request on the original backend.
            command("env","KDA_ORIGINAL_REFERENCE=1","bash","run.sh","kda","generate","--mode","formal")
            return
        command("bash","kda_fused.sh","formal")
        command("bash","close_panel.sh","kda")


if __name__=="__main__":main()
