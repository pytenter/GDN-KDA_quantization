"""Hand one KDA device over at a scored request boundary; preserve its question assignment."""
from contextlib import ExitStack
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

HERE = Path(__file__).resolve().parent
ROOT = Path.cwd()
STATUS = ROOT/"run/kda_cuda_graph/handover"
QUAL = ROOT/"run/kda_cuda_graph/qualification"


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        json.dump(obj, f, sort_keys=True)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def try_lock(file):
    try:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        return False


def held(path):
    if not path.exists():
        return False
    with path.open("rb") as f:
        return not try_lock(f)


def drain(gpu, units, base, parent_id):
    while not try_lock(gpu):
        active = [p for p in units if (p/"start.json").is_file() and held(p/"worker.lock")]
        if not active:
            time.sleep(1)
            continue
        assert len(active) == 1, active
        unit = active[0]
        assert read(unit/"start.json")["runtime"]["backend_id"] == parent_id
        pending = [p for p in units[units.index(unit)+1:] if not (p/"validated.json").exists()]
        if not pending:
            fcntl.flock(gpu, fcntl.LOCK_EX)
            break
        nxt = pending[0]
        nxt.mkdir(parents=True, exist_ok=True)
        with (nxt/"worker.lock").open("a+") as fence:
            if not try_lock(fence) or (nxt/"start.json").exists():
                time.sleep(0.4)
                continue
            save(STATUS/"draining.json", dict(utc=now(), current=str(unit.relative_to(base)),
                 next=str(nxt.relative_to(base)), start_sha256=sha(unit/"start.json")))
            fcntl.flock(gpu, fcntl.LOCK_EX)
            assert read(unit/"validated.json")["sha256"] == sha(unit/"result.json") == read(unit/"score.json")["result_sha256"]
            assert not (nxt/"start.json").exists()
            break
    assert not any(held(p/"worker.lock") for p in units)
    for p in units:
        if (p/"start.json").exists():
            assert read(p/"validated.json")["sha256"] == read(p/"score.json")["result_sha256"] == sha(p/"result.json"), p
    save(STATUS/"acquired.json", dict(utc=now(), prior_completed=sum((p/"validated.json").exists() for p in units)))


def run(action, questions=()):
    shell = ROOT/"kda_fused.sh"
    env_prefix, marker, _ = shell.read_text().partition('if [[ "$1" == fixture ]]')
    assert marker and 'export CUDA_VISIBLE_DEVICES=' in env_prefix
    command = ["bash", "-c", env_prefix+'exec "$py" -u -B "$@"', str(shell), str(HERE/"graph_run.py"), action]
    if questions:
        command += ["--questions", *map(str, questions)]
    slot = ROOT.name
    env = dict(os.environ)
    if slot in ("slot0", "slot1"):
        cache = ROOT.parent/"cache"/slot
        env.update(TRITON_CACHE_DIR=str(cache/"triton"), CUDA_CACHE_PATH=str(cache/"cuda"),
                   XDG_CACHE_HOME=str(cache), HF_HOME=str(cache/"hf"))
    log = STATUS/(action+"-"+str(time.time_ns())+".log")
    with log.open("x") as out, subprocess.Popen(command, cwd=ROOT, env=env, stdout=out, stderr=subprocess.STDOUT) as process:
        fields = (Path("/proc")/str(process.pid)/"stat").read_text().rsplit(")",1)[1].split()
        save(STATUS/"worker.json", dict(utc=now(), pid=process.pid, ticks=fields[19], action=action,
             gpu=read(ROOT/"run/kda_fused/qualification/qualified.json")["gpu"], log=str(log), questions=questions))
        rc = process.wait()
    save(STATUS/(action+"_exit.json"), dict(utc=now(), pid=process.pid, ticks=fields[19], returncode=rc, log=str(log)))
    return rc


def serve(name):
    local = name.startswith("slot")
    if local:
        control = ROOT.parent/"transport/control"
        gpu_path = ROOT/"slot.lock"
        assert ROOT.name == name
    else:
        experiment = ROOT.parent.parent
        control = experiment/"run/kda_rental_20261201"
        gpu_path = experiment/"run/kda.gpu.lock"
    plan = read(control/"assignment.json")
    assert sha(ROOT/"run/kda/endpoint_protocol.json") == plan["protocol_sha256"] and plan["seeds"] == [1]
    questions = plan["questions"][name]
    base = ROOT/"run/kda/endpoints/formal"
    units = [base/f"aime26_{n:02}"/"1"/label for n in questions for label in plan["methods"]]
    STATUS.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        driver = stack.enter_context((STATUS/"manager.lock").open("a+"))
        if not try_lock(driver):
            raise RuntimeError("A graph handover already owns this device")
        gpu = stack.enter_context(gpu_path.open("a+"))
        parent = read(ROOT/"run/kda_fused/qualification/qualified.json")
        if not local and not (control/"handoff/acquired.json").exists():
            # Inherit the existing coordinator's fence, in FIFO order. It finishes
            # its original request and allocates its shard before our handover.
            previous = read(control/"handoff/draining.json")
            old = ROOT/"run/kda"/previous["draining"]
            nxt = ROOT/"run/kda"/previous["reserved_next"]
            assert old in units and nxt in units and sha(old/"start.json") == previous["start_sha256"]
            with (nxt/"worker.lock").open("a+") as fence:
                fcntl.flock(fence, fcntl.LOCK_EX)
                if not (nxt/"start.json").exists():
                    while not (control/"handoff/acquired.json").exists():
                        time.sleep(0.5)
                    fcntl.flock(gpu, fcntl.LOCK_EX)
                    assert read(old/"validated.json")["sha256"] == read(old/"score.json")["result_sha256"]
        drain(gpu, units, base, parent["backend_id"])
        # On a failed qualification keep the exception and wait for a corrected
        # implementation. Never publish a failed comparison as a formal result.
        while True:
            revision = [sha(HERE/file) for file in ("runtime.py", "graph_run.py")]
            if run("qualify") == 0 and run("smoke") == 0:
                break
            save(STATUS/"qualification_incident.json", dict(utc=now(), revision=revision))
            while [sha(HERE/file) for file in ("runtime.py", "graph_run.py")] == revision:
                if (STATUS/"resume_eager").exists():
                    subprocess.run(["bash","kda_fused.sh","formal","--questions",*map(str,questions),"--seeds","1"],check=True)
                    return
                time.sleep(2)
        if local:
            target = ROOT.parent/"transport/out/graph_qualification"/name
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                with tempfile.TemporaryDirectory(dir=target.parent) as temp:
                    stage = Path(temp)/"evidence"
                    stage.mkdir()
                    for file in ("runtime","qualified","smoke","replay","speed"):
                        shutil.copy2(QUAL/(file+".json"), stage/(file+".json"))
                    stage.rename(target)
            assert sha(target/"qualified.json") == sha(QUAL/"qualified.json")
        save(STATUS/"qualified.json", dict(utc=now(), admission=sha(QUAL/"qualified.json"), smoke=sha(QUAL/"smoke.json")))
        # The returning CPU importer verifies and authorizes this exact deployment.
        if local:
            accept = control/("graph_"+name+".json")
            while not accept.exists():
                time.sleep(2)
            assert read(accept)["admission"] == sha(QUAL/"qualified.json")
            assert read(accept)["smoke"] == sha(QUAL/"smoke.json")
        rc = run("formal", questions)
        if rc:
            raise SystemExit(rc)
        assert all(read(p/"validated.json")["sha256"] == read(p/"score.json")["result_sha256"] == sha(p/"result.json") for p in units)
        if not local:
            save(control/"handoff/origin_finished.json", dict(assignment_sha256=sha(control/"assignment.json"), questions=questions))
        save(STATUS/"finished.json", dict(utc=now(), count=len(units), assignment_sha256=sha(control/"assignment.json")))


if __name__ == "__main__":
    serve(sys.argv[1])
