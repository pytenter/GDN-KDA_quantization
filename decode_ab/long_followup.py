"""Finish this study's GDN long-prefix follow-up within its existing exclusive card lease."""
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from datetime import datetime, timezone

from select_trials import select as select_trials

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "run/decode_ab_20261201"
TARGET = OUT / "gdn"
RECOVERY = OUT / "long_followup"
UUID = "GPU-ea000002-0000-4000-8000-000000000002"


def read(path):
    return json.loads(path.read_bytes())


def save(path, value):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n")
    tmp.replace(path)


def now():
    return datetime.now(timezone.utc).isoformat()


def verify_card_idle():
    raw = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid",
                                   "--format=csv,noheader,nounits"], text=True)
    if any(row.split(",")[0].strip() == UUID for row in raw.splitlines()):
        raise RuntimeError("The reserved GPU still has a compute process")


def attempt(prefix, pool, pairs):
    folder = RECOVERY / ("prefix%d_pool%d" % (prefix, pool))
    folder.mkdir()
    env = dict(os.environ, DECODE_AB_OUT=str(folder), DECODE_AB_EXTRA="0",
               DECODE_AB_TIMING_PREFIX=str(prefix), DECODE_AB_NATIVE_PREFILL_ONLY="1")
    command = ["bash", str(BASE/"decode_ab/run_bench.sh"), "gdn", "long",
               "--rounds", "2", "--pool", str(pool), "--pairs", ",".join(pairs)]
    started = now()
    with (folder/"worker.log").open("x") as log:
        code = subprocess.run(command, cwd=BASE, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    save(folder/"exit.json", {"rc": code, "started": started, "ended": now(), "command": command,
                              "timing_prefix": prefix, "max_total_tokens": pool})
    if code:
        tail=(folder/"worker.log").read_bytes()[-14000:].lower()
        if b"out of memory" in tail:
            return False
        raise RuntimeError("Unexpected long-prefix error in " + str(folder/"worker.log"))
    destination = TARGET / ("speed_" + str(prefix))
    destination.mkdir(exist_ok=True)
    for pair in pairs:
        name=pair.replace("/", "__") + ".json"
        source=folder/"gdn"/destination.name/name
        value=read(source)
        assert value["prefix"]==value["prefill_chunk_size"]==prefix and len(value["runs"])==4
        assert value["input"]==read(TARGET/"speed_4096"/name)["input"]
        assert not (destination/name).exists()
        shutil.copy2(source, destination/name)
    save(RECOVERY/"accepted.json", {"prefix":prefix, "max_total_tokens":pool, "native_single_extend":True,
                                     "pairs":pairs, "runtime":str((folder/"gdn/long_runtime.json").relative_to(OUT)),
                                     "ended":now()})
    return True


def run():
    # Keep the same scored question boundary using the formal runner's existing
    # per-unit lock. The active isolated AIME comparisons finish unaltered.
    import window as original
    RECOVERY.mkdir(exist_ok=True,parents=True)
    os.chdir(original.COHORT)
    sw = original.load_controller()
    status = original.STATUS
    cohort = original.COHORT
    control = original.CONTROL
    endpoints = cohort/"run/kda/endpoints/formal"
    qualification = cohort/"run/kda_cuda_graph/qualification/qualified.json"
    plan=read(control/"assignment.json")
    questions=plan["questions"]["origin"]
    handover=read(OUT/"handover.json")
    cert=handover["cert"]
    nxt=endpoints/handover["next"]
    finished=endpoints/handover["current"]
    assert original.closed(sw,finished) and sw.sha(qualification)==cert
    assert not (nxt/"start.json").exists()
    assert read(TARGET/"long_exit.json")["rc"]!=0
    with ExitStack() as stack:
        guard=stack.enter_context((RECOVERY/"followup.lock").open("a+"))
        if not sw.try_lock(guard):
            raise RuntimeError("A follow-up already owns this boundary")
        if (RECOVERY/"reservation.json").exists():
            raise RuntimeError("The follow-up is already recorded")
        # Preserve the first supervisor's launch and its real exit at the fence.
        with (nxt/"worker.lock").open("a+") as fence:
            assert sw.try_lock(fence) and not (nxt/"start.json").exists()
            manager=stack.enter_context((status/"manager.lock").open("a+"))
            card=stack.enter_context((BASE/"run/kda.gpu.lock").open("a+"))
            assert sw.held(status/"manager.lock") and sw.held(BASE/"run/kda.gpu.lock")
            save(RECOVERY/"reservation.json",{"pid":os.getpid(),"utc":now(),"current":handover["current"],
                 "next":handover["next"],"certificate":cert,"active":read(OUT/"active_benchmark.json")})
            fcntl.flock(manager,fcntl.LOCK_EX)
            fcntl.flock(card,fcntl.LOCK_EX)
            fenced=read(status/"formal_exit.json")
            worker=read(status/"worker.json")
            assert read(TARGET/"answer_exit.json")["rc"]==0 and (OUT/"benchmark_done.json").is_file()
            assert fenced["pid"]==worker["pid"] and fenced["pid"]!=handover["worker"]["pid"]
            assert fenced["returncode"]!=0 and b"BlockingIOError" in Path(fenced["log"]).read_bytes()[-8192:]
            assert not (nxt/"start.json").exists() and original.closed(sw,finished)
            save(RECOVERY/"card_acquired.json",{"utc":now(),"unstarted":handover["next"],
                 "boundary_worker":worker,"boundary_exit":fenced})
        try:
            verify_card_idle()
            for case in read(TARGET/"selection.json")["answers"]:
                evidence=read(TARGET/"answers"/case.replace("/","__")/"comparison.json")
                assert {"reference","candidate","id"} <= set(evidence)
            candidates=read(TARGET/"selection.json")["long"]
            for prefix, pool in ((49152,50176),(32768,34048),(16384,17920)):
                if attempt(prefix,pool,candidates):
                    break
            else:
                raise RuntimeError("None of the three native single-extend lengths fit")
            save(TARGET/"selection.json",select_trials(OUT,"gdn"))
        except Exception:
            import traceback
            save(RECOVERY/"error.json",{"utc":now(),"trace":traceback.format_exc()})
        finally:
            assert sw.sha(qualification)==cert
            save(RECOVERY/"original_resume.json",{"utc":now(),"cert":cert,"questions":questions,
                                                   "backend":read(qualification)["backend_id"]})
            finish_original(sw, questions, endpoints, plan, control, status)


def finish_original(sw, questions, endpoints, plan, control, status):
    import window as original
    assert sw.ROOT.samefile(original.COHORT) and sw.STATUS.samefile(status)
    rc=sw.run("formal",questions)
    if rc:
        raise SystemExit(rc)
    units=[endpoints/f"aime26_{n:02}"/"1"/m for n in questions for m in plan["methods"]]
    assert all(original.closed(sw,u) for u in units)
    sw.save(control/"handoff/origin_finished.json",
            dict(assignment_sha256=sw.sha(control/"assignment.json"),questions=questions))
    sw.save(status/"finished.json",dict(utc=sw.now(),count=len(units),assignment_sha256=sw.sha(control/"assignment.json")))


def restore_only():
    import window as original
    # The original controller binds ROOT to the current directory during import.
    os.chdir(original.COHORT)
    sw=original.load_controller()
    endpoints=original.COHORT/"run/kda/endpoints/formal"
    plan=read(original.CONTROL/"assignment.json")
    launch=read(RECOVERY/"original_resume.json")
    handover=read(OUT/"handover.json")
    assert launch["questions"]==plan["questions"]["origin"]
    assert (RECOVERY/"accepted.json").is_file() and sw.ROOT.samefile(original.COHORT)
    assert sw.STATUS.samefile(original.STATUS) and original.closed(sw,endpoints/handover["current"])
    assert sw.sha(original.COHORT/"run/kda_cuda_graph/qualification/qualified.json")==launch["cert"]
    with ExitStack() as stack:
        for lockfile in (RECOVERY/"followup.lock",original.STATUS/"manager.lock",BASE/"run/kda.gpu.lock"):
            handle=stack.enter_context(lockfile.open("a+"))
            if not sw.try_lock(handle):
                raise RuntimeError("A live operator owns "+str(lockfile))
        assert not (endpoints/handover["next"]/"start.json").exists()
        failed=read(RECOVERY/"card_acquired.json")["boundary_exit"]
        assert read(original.STATUS/"formal_exit.json")==failed
        assert b"FileNotFoundError" in (RECOVERY/"lease.log").read_bytes()[-1500:]
        verify_card_idle()
        assert not (RECOVERY/"resume_recovery.json").exists()
        save(RECOVERY/"resume_recovery.json",{"utc":now(),"cwd":str(sw.ROOT),"cert":launch["cert"],
             "before_gpu_launch":True,"cause":"earlier follow-up imported the original controller from the study root"})
        finish_original(sw,launch["questions"],endpoints,plan,original.CONTROL,original.STATUS)


if __name__=="__main__":
    if sys.argv[1:]==["--restore-only"]:
        restore_only()
    else:
        assert not sys.argv[1:]
        run()
