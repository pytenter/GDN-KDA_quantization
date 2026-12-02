"""Resume the unchanged original Ling KDA queue only after verified pre-claim capacity failures."""
import fcntl
import os
from pathlib import Path
import subprocess
import time
from prepare import B,LG1,read,write
from gdn_return import atomic

EXT=B/"cohorts/kda_176k_canonical60"
OPS=EXT/"ops"
STATE=B/"run/fleet_swap_20261202/origin-recovery"


def recover():
    STATE.mkdir(parents=True,exist_ok=True)
    while not (OPS/"finished.json").is_file():
        incident=OPS/"incident.json"
        status=read(OPS/"worker_status.json")
        logfile=Path(status["log"])
        exitfile=logfile.with_suffix(".exit.json")
        original=read(exitfile)
        assert original["returncode"]!=0 and str(logfile) in read(incident)["error"]
        trace=logfile.read_text(errors="replace")
        weight_oom=("OutOfMemoryError" in trace and "create_weights(" in trace and "load_model" in trace)
        if not weight_oom and "Loaded weights leave no GPU memory for the KV cache" not in trace and not ("max_total_tokens=" in trace and "profiled value" in trace and "max_total_num_tokens" in trace and "AssertionError" in trace):
            raise RuntimeError(f"failure is not a pre-claim capacity rejection: {logfile}")
        case=EXT/"run/kda/endpoints/formal"/status["question"]/str(status["seed"])
        assert not list(case.glob("*/start.json")),case
        # The actual successful 180224-token process used 17178 MiB, with static fraction .8.
        # SGLang still performs its own mandatory full-context memory admission.
        stable=0
        while True:
            s=int(subprocess.check_output(["nvidia-smi","--id=GPU-"+LG1,"--query-gpu=memory.free","--format=csv,noheader,nounits"],text=True))
            atomic(STATE/"state.json",dict(state="waiting_for_capacity",free_mib=s,question=status["question"],seed=status["seed"],
                                         preserved_exit=str(exitfile),unix=time.time()))
            stable=stable+1 if s>=21473 else 0
            if stable>=5:break
            time.sleep(8)
        with (OPS/"manager.lock").open("a+") as man, (B/"run/kda.gpu.lock").open("a+") as g:
            fcntl.flock(man,fcntl.LOCK_EX|fcntl.LOCK_NB)
            try:
                fcntl.flock(g,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                time.sleep(5)
                continue
            assert not list(case.glob("*/start.json"))
            archive=OPS/"incidents"/("preclaim-"+exitfile.stem+".json")
            archive.parent.mkdir(exist_ok=True)
            if not archive.exists():os.link(incident,archive)
            assert read(archive)==read(incident)
            incident.unlink()
        with (STATE/(logfile.stem+"-resume.log")).open("a") as report, subprocess.Popen(
                ["python3","-Bu",str(B/"kda_canonical60/serve.py"),"origin"],cwd=B,stdout=report,stderr=subprocess.STDOUT) as child:
            atomic(STATE/"state.json",dict(state="original_manager_resumed",pid=child.pid,preclaim_failed_log=str(logfile),free_mib=s))
            rc=child.wait()
        write(STATE/(logfile.stem+"-resume-exit.json"),dict(pid=child.pid,returncode=rc))
        if rc==0:
            assert (OPS/"finished.json").is_file()
            return
        time.sleep(90)


if __name__=="__main__":
    STATE.mkdir(parents=True,exist_ok=True)
    with (STATE/"manager.lock").open("a+") as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        recover()

