"""Wait for an original shard, then run its disjoint Canonical60 additions on the same GPU."""
import os
from pathlib import Path
import subprocess
import sys
import time
from canon_panel import (CONTROL, EXPERIMENT, HERE, RENTAL, checked_score, cpu_score, formal, lock, now,
                         pairs, panel, parent, question, read, relative, sha, workspace, write)


def finished(root, n, seed, method, plan, protocol):
    unit = formal(root) / relative(n, seed, method)
    if not (unit / "validated.json").is_file():
        return False
    if not (unit / "score.json").is_file():
        cpu_score(root, unit / "validated.json")
    score = checked_score(unit, n, seed, method, plan["protocol_sha256"], protocol["cases"][question(n)])
    assert sha(unit / "result.json") == score["result_sha256"]
    return True


def serve(slot):
    root, prior = workspace(slot), parent(slot)
    ops = root / "ops"
    ops.mkdir(exist_ok=True)
    plan, protocol = panel(slot)
    assert read(root / "installed.json")["plan"] == sha(root / "assignment.json")
    labels = plan["methods"]
    status = ops / "worker_status.json"
    todo = pairs(plan, slot)
    gpu_lock = EXPERIMENT / "run/kda.gpu.lock" if slot == "origin" else prior / "slot.lock"
    with (ops / "manager.lock").open("a+") as manager:
        lock(manager)
        old_done = prior / "run/kda_cuda_graph/handover/finished.json"
        write(status, dict(utc=now(), state="waiting_for_original_shard", slot=slot, pid=os.getpid(),
                           additional=len(todo)*len(labels), original_completion=str(old_done)))
        while not old_done.is_file():
            time.sleep(12)
        evidence = read(old_done)
        old_questions = [q for q in plan["questions"][slot] if q >= 11]
        assert evidence["assignment_sha256"] == plan["original_assignment_sha256"]
        assert evidence["count"] == len(old_questions)*len(labels)
        for n in old_questions:
            for m in labels:
                unit = formal(prior) / relative(n, 1, m)
                s = checked_score(unit, n, 1, m, plan["original_protocol_sha256"], protocol["cases"][question(n)])
                assert sha(unit / "result.json") == s["result_sha256"]
        shell = prior / "kda_fused.sh"
        prefix, marker, _ = shell.read_text().partition('if [[ "$1" == fixture ]]')
        assert marker and "export CUDA_VISIBLE_DEVICES=" + plan["devices"][slot]["uuid"] in prefix
        env = dict(os.environ)
        if slot != "origin":
            cache = RENTAL / "cache" / slot
            env.update(TRITON_CACHE_DIR=str(cache / "triton"), CUDA_CACHE_PATH=str(cache / "cuda"),
                       XDG_CACHE_HOME=str(cache), HF_HOME=str(cache / "hf"))
        for n, seed in todo:
            if slot == "origin":
                # The original importer may need the same GPU for its final paired readouts.
                if (not (CONTROL / "complete.json").exists() and
                    len(list(formal(prior).glob("*/*/*/score.json"))) == plan["legacy"]["requests"]):
                    write(status, dict(utc=now(), state="yielding_to_original_final_readouts", slot=slot, pid=os.getpid()))
                    time.sleep(45)
            with gpu_lock.open("a+") as gpu:
                lock(gpu, blocking=True)
                completed = [finished(root, n, seed, m, plan, protocol) for m in labels]
                if all(completed):
                    continue
                log = ops / f"{question(n)}-s{seed}-{time.time_ns()}.log"
                command = ["bash", "-c", prefix + 'exec "$py" -u -B "$@"', str(shell),
                           str(HERE / "worker.py"), "generate", slot, str(n), str(seed)]
                with log.open("x") as out, subprocess.Popen(command, cwd=prior, env=env, stdout=out,
                         stderr=subprocess.STDOUT, pass_fds=(gpu.fileno(),)) as child:
                    write(status, dict(utc=now(), state="generating", slot=slot, pid=os.getpid(), worker=child.pid,
                                       question=question(n), seed=seed, log=str(log), gpu=plan["devices"][slot]["uuid"]))
                    code = child.wait()
                write(log.with_suffix(".exit.json"), dict(utc=now(), returncode=code, question=question(n), seed=seed))
                if code:
                    raise RuntimeError(f"GPU child exited {code}; see {log}")
                assert all(finished(root, n, seed, m, plan, protocol) for m in labels)
        receipt = dict(utc=now(), state="complete", slot=slot, requests=len(todo)*len(labels),
                       plan_sha256=sha(root / "assignment.json"))
        write(status, receipt)
        write(ops / "finished.json", receipt)
        if slot != "origin":
            write(RENTAL / "transport/out/canonical60" / slot / "finished.json", receipt)


if __name__ == "__main__":
    slot = sys.argv[1]
    try:
        serve(slot)
    except BlockingIOError:
        raise
    except Exception as exc:
        write(workspace(slot) / "ops/incident.json", dict(utc=now(), error=repr(exc), slot=slot))
        raise

