"""Reserve the original KDA card between scored units for an isolated benchmark, then resume its shard."""
from contextlib import ExitStack
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
OUT=BASE/"run/decode_ab_20261201"
COHORT=BASE/"cohorts/kda_176k"
CONTROL=BASE/"run/kda_rental_20261201"
STATUS=COHORT/"run/kda_cuda_graph/handover"


def load_controller():
    spec=importlib.util.spec_from_file_location("original_kda_controller",CONTROL/"kda_cuda_graph/switch.py")
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def closed(sw,p):
    return sw.read(p/"validated.json")["sha256"]==sw.sha(p/"result.json")==sw.read(p/"score.json")["result_sha256"]


def trials(sw):
    # A finite list. An unsuccessful candidate or benchmark is retained independently.
    command=["bash",str(HERE/"run_bench.sh")]
    for kind in ("kda","gdn"):
        for action,extra in [("replay",[]),("speed",["--rounds","4"])]:
            launch(sw,kind,action,command+[kind,action]+extra)
    for kind in ("kda","gdn"):
        selection=subprocess.run([sys.executable,str(HERE/"select_trials.py"),str(OUT),kind],
                                 text=True,stdout=subprocess.PIPE,check=True)
        picked=json.loads(selection.stdout)
        sw.save(OUT/kind/"selection.json",picked)
        pairs=picked["long"]
        if pairs:
            launch(sw,kind,"long",command+[kind,"long","--rounds","2","--pairs",",".join(pairs)])
        selection=subprocess.run([sys.executable,str(HERE/"select_trials.py"),str(OUT),kind],
                                 text=True,stdout=subprocess.PIPE,check=True)
        picked=json.loads(selection.stdout)
        sw.save(OUT/kind/"selection.json",picked)
        if picked["answers"]:
            launch(sw,kind,"answer",command+[kind,"answer","--pairs",",".join(picked["answers"])])


def launch(sw,kind,name,command):
    (OUT/kind).mkdir(exist_ok=True)
    log=OUT/kind/(name+"-"+str(time.time_ns())+".log")
    with log.open("x") as f:
        tick=time.time()
        child=subprocess.Popen(command,cwd=BASE,stdout=f,stderr=subprocess.STDOUT)
        sw.save(OUT/"active_benchmark.json",dict(kind=kind,stage=name,pid=child.pid,started=sw.now(),log=str(log)))
        rc=child.wait()
    sw.save(OUT/kind/(name+"_exit.json"),dict(rc=rc,elapsed=time.time()-tick,log=str(log),command=command))
    print(kind,name,rc,flush=True)
    return rc


def main():
    os.chdir(COHORT)
    sw=load_controller()
    OUT.mkdir(parents=True,exist_ok=True)
    plan=sw.read(CONTROL/"assignment.json")
    assert plan["seeds"]==[1] and sw.sha(COHORT/"run/kda/endpoint_protocol.json")==plan["protocol_sha256"]
    questions=plan["questions"]["origin"]
    base=COHORT/"run/kda/endpoints/formal"
    units=[base/f"aime26_{n:02}"/"1"/m for n in questions for m in plan["methods"]]
    with ExitStack() as stack:
        own=stack.enter_context((OUT/"access.lock").open("a+"))
        if not sw.try_lock(own):raise RuntimeError("Trial already has an owner")
        if (OUT/"benchmark_done.json").exists():raise RuntimeError("Trial already closed")
        manager=stack.enter_context((STATUS/"manager.lock").open("a+"))
        gpu=stack.enter_context((BASE/"run/kda.gpu.lock").open("a+"))
        assert sw.held(STATUS/"manager.lock") and sw.held(BASE/"run/kda.gpu.lock")
        worker=sw.read(STATUS/"worker.json")
        assert worker["action"]=="formal" and worker["questions"]==questions
        proc=Path("/proc")/str(worker["pid"])
        assert proc.joinpath("stat").read_text().rsplit(")",1)[1].split()[19]==str(worker["ticks"])
        assert b"graph_run.py\x00formal\x00" in proc.joinpath("cmdline").read_bytes()
        qual=COHORT/"run/kda_cuda_graph/qualification"
        cert=sw.sha(qual/"qualified.json")
        while True:
            active=[p for p in units if (p/"start.json").is_file() and sw.held(p/"worker.lock")]
            if not active:
                time.sleep(.5)
                continue
            assert len(active)==1
            unit=active[0]
            pending=[p for p in units[units.index(unit)+1:] if not (p/"start.json").exists()]
            if not pending:raise RuntimeError("Original shard is at its final unit, wait for normal completion")
            nxt=pending[0]
            nxt.mkdir(exist_ok=True,parents=True)
            with (nxt/"worker.lock").open("a+") as fence:
                if not sw.try_lock(fence) or (nxt/"start.json").exists():continue
                sw.save(OUT/"handover.json",dict(when=sw.now(),current=str(unit.relative_to(base)),
                         next=str(nxt.relative_to(base)),worker=worker,cert=cert))
                fcntl.flock(manager,fcntl.LOCK_EX)
                fcntl.flock(gpu,fcntl.LOCK_EX)
                break
        # The original worker has exited at the unstarted next unit. Only the expected fence
        # is an admissible handover; unrelated generation failures retain their original evidence.
        exit_record=sw.read(STATUS/"formal_exit.json")
        tail=Path(exit_record["log"]).read_bytes()[-8192:]
        assert exit_record["pid"]==worker["pid"] and exit_record["returncode"]!=0
        assert b"BlockingIOError" in tail and not (nxt/"start.json").exists()
        assert closed(sw,unit) and all(closed(sw,p) for p in units if (p/"start.json").exists())
        sw.save(OUT/"card_acquired.json",dict(utc=sw.now(),previous_exit=exit_record,
                                             closed=sum((p/"validated.json").exists() for p in units)))
        try:
            trials(sw)
        except BaseException:
            sw.save(OUT/"experiment_error.json",dict(trace=traceback.format_exc()))
        finally:
            sw.save(OUT/"benchmark_done.json",dict(utc=sw.now()))
            assert sw.sha(qual/"qualified.json")==cert
            sw.save(OUT/"resume.json",dict(utc=sw.now(),questions=questions,
                                          frozen_backend=sw.read(qual/"qualified.json")["backend_id"]))
            rc=sw.run("formal",questions)
            if rc:raise SystemExit(rc)
            assert all(closed(sw,p) for p in units)
            sw.save(CONTROL/"handoff/origin_finished.json",dict(assignment_sha256=sw.sha(CONTROL/"assignment.json"),questions=questions))
            sw.save(STATUS/"finished.json",dict(utc=sw.now(),count=len(units),assignment_sha256=sw.sha(CONTROL/"assignment.json")))


if __name__=="__main__":
    main()
