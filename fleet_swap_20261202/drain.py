"""Drain only the old placement. Take the first future request lock before a GPU can claim it."""
import ctypes
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import signal
import sys
import time

LING = Path("/srv/recurrent-assets/experiments/GDN_KDA_HADAMARD_MIXED_WRITEBACK_20261128")
RENT = Path("/srv/recurrent-rental/kda-176k-20261201")
ROPS = Path("/srv/recurrent-rental/gdn-handoff")


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def write(p, **values):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(utc=utc(), **values), sort_keys=True) + "\n")
    tmp.replace(p)


def identity(pid, tick, fragment):
    proc = Path("/proc") / str(pid)
    try:
        raw = (proc / "stat").read_text().rsplit(")", 1)[1].split()
        args = (proc / "cmdline").read_bytes().split(b"\x00")
        return raw[19] == tick and raw[0] != "Z" and any(fragment in a.decode() for a in args)
    except (FileNotFoundError, ProcessLookupError):
        return False


def retire_idle(slot, pid, tick, manager_lock):
    if not identity(pid, tick, "kda_canonical60/serve.py"):
        return
    proc = Path("/proc") / str(pid)
    if (proc / "task" / str(pid) / "children").read_text().strip():
        return
    status = read(RENT / "canonical60" / slot / "ops/worker_status.json")
    if status["pid"] != pid:
        raise RuntimeError("KDA placement owner changed")
    if slot == "slot1" and status["state"] != "waiting_for_original_shard":
        return
    with manager_lock.open("rb") as fd:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return
        except BlockingIOError:
            pass
    assert platform.machine() == "x86_64"
    libc = ctypes.CDLL(None, use_errno=True)
    handle = libc.syscall(434, pid, 0)
    if handle < 0:
        err = ctypes.get_errno()
        if err == 3:
            return
        raise OSError(err, os.strerror(err))
    try:
        if identity(pid, tick, "kda_canonical60/serve.py") and not (proc / "task" / str(pid) / "children").read_text().strip():
            rc = libc.syscall(424, handle, int(signal.SIGTERM), ctypes.c_void_p(), 0)
            if rc < 0 and ctypes.get_errno() != 3:
                raise OSError(ctypes.get_errno(), "pidfd_send_signal")
    finally:
        os.close(handle)


def terminal(formal, n, methods, failures):
    proof = {}
    for m in methods:
        unit = formal / n / "1" / m
        v, s = unit / "validated.json", unit / "score.json"
        if v.exists() and s.exists():
            a, b = read(v), read(s)
            assert a["sha256"] == b["result_sha256"] == sha(unit / "result.json")
            proof[m] = {"result_sha256": a["sha256"], "score_sha256": sha(s)}
        elif (n + "/1/" + m) in failures:
            rec = failures[n + "/1/" + m]
            assert not v.exists() and not s.exists() and rec["start_sha256"] == sha(unit / "start.json")
            assert rec["status"] == "nonfinite_logits_unscored" and rec["log_sha256"] == sha(LING / rec["log"])
            proof[m] = {"retained_failure": rec["log_sha256"]}
        else:
            return None
    return proof


def drain(slot):
    is_gdn = slot == "gdn"
    ops = (LING / "run/fleet_swap_20261202" if is_gdn else ROPS) / "drain" / slot
    ops.mkdir(parents=True, exist_ok=True)
    if (ops / "complete.json").exists():
        return
    if is_gdn:
        root = LING / "run/gdn_sglang"
        formal = future_base = root / "endpoints/formal"
        methods = read(root / "endpoint_protocol.json")["formal_methods"]
        n, next_q, seed = 30, 1, 2
    else:
        ext = RENT / "canonical60" / slot
        current = RENT / slot if slot == "slot1" else ext
        formal = current / "run/kda/endpoints/formal"
        future_base = ext / "run/kda/endpoints/formal"
        methods = read(ext / "assignment.json")["methods"]
        n, next_q, seed = (9, 1, 2) if slot == "slot0" else (29, 2, 1)
    future = future_base / f"aime26_{next_q:02}" / str(seed) / methods[0]
    future.mkdir(parents=True, exist_ok=True)
    with (ops / "manager.lock").open("a+") as manager, (future / "worker.lock").open("a+") as guard:
        fcntl.flock(manager, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert not (future / "start.json").exists(), "future question already started before the fence"
        write(ops / "armed.json", current=n, seed=1, future=str(future), pid=os.getpid(), methods=methods)
        # The waiting expansion manager is separate from the live legacy worker on slot1.
        if slot == "slot1":
            retire_idle(slot, 37397, "38443914", ext / "ops/manager.lock")
        name = f"aime26_{n:02}"
        while True:
            failed = {}
            if is_gdn:
                rows = [read(p) for p in (root / "continuation_20261129/failures").glob("*.json")]
                failed = {r["unit"]: r for r in rows}
            evidence = terminal(formal, name, methods, failed)
            if is_gdn and not evidence and not identity(2547755, "886644381", "switch.py"):
                from gdn_boundary import finish_question
                finish_question()
                continue
            if evidence:
                if is_gdn:
                    # The old owner validates all completed config receipts and supervises its own child.
                    closed = not identity(2547755, "886644381", "switch.py")
                elif slot == "slot1":
                    closed = (RENT / slot / "run/kda_cuda_graph/handover/finished.json").exists() and not identity(37397, "38443914", "kda_canonical60/serve.py")
                else:
                    exits = [read(f) for f in (ext / "ops").glob(name + "-s1-*.exit.json")]
                    if any(row["returncode"] == 0 for row in exits):
                        retire_idle(slot, 37392, "38443914", ext / "ops/manager.lock")
                    closed = any(row["returncode"] == 0 for row in exits) and not identity(37392, "38443914", "kda_canonical60/serve.py")
                if closed:
                    assert not (future / "start.json").exists()
                    write(ops / "complete.json", current=n, seed=1, next_unstarted=str(future), receipts=evidence)
                    return
            time.sleep(3)


if __name__ == "__main__":
    assert sys.argv[1] in ("gdn", "slot0", "slot1")
    drain(sys.argv[1])

