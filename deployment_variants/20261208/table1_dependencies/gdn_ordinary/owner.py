"""A durable card-local queue. The existing RULER worker keeps its assigned GPU until completion."""
from argparse import ArgumentParser
from contextlib import ExitStack
import fcntl
import os
from pathlib import Path
import subprocess
from tempfile import mkdtemp
import time
import traceback

from table1_common import (DEVICES, MODES, PYTHON, ROOT, SGLANG, SGLANG_COMMIT, STUDY, digest, frozen_inputs,
                    jobs_for, read, save, unit_path, utc, verify_unit)

FROZEN = STUDY / "run/dual_4090_splitverify_replay_20261204.n5KCF3"
RULER = STUDY / "run/ruler_128k_dual_budget_20261206"
CUDA = Path("/srv/recurrent-assets/toolchains/ling-aime26-cuda-12.8")
GCC = Path("/srv/recurrent-assets/.conda/envs/spatialcoc/bin/x86_64-conda-linux-gnu-gcc")
GXX = GCC.with_name(GCC.name[:-3] + "g++")


def held_lock(path, stack):
    handle = stack.enter_context(path.open("a"))
    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return handle


def device_clear(gpu):
    raw = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid", "--format=csv,noheader"], text=True)
    return gpu not in {line.strip() for line in raw.splitlines()}


def acquire_slot(slot, status, stack):
    previous = ("gdn", "kda")[slot]
    gpu = DEVICES[slot]
    marker = RULER / "controls" / previous / "owner.current"
    while True:
        owner = Path(marker.read_text().strip()) if marker.is_file() else None
        exit_code = owner / "exit.code" if owner else None
        terminal = exit_code.read_text().strip() if exit_code and exit_code.is_file() else None
        completed = len(list((RULER / "cases" / previous).glob("*/*/*/result.json")))
        if terminal == "0" and completed == 800:
            with ExitStack() as candidate:
                try:
                    leases = [held_lock(STUDY / "run" / f"{previous}.gpu.lock", candidate),
                              held_lock(FROZEN / f"{previous}.lock", candidate)]
                except BlockingIOError:
                    leases = []
                if leases and marker.read_text().strip() == str(owner) and device_clear(gpu):
                    stack.enter_context(candidate.pop_all())
                    save(status, dict(phase="admitted", gpu=gpu, updated=utc(), ruler=previous, ruler_rows=completed,
                         ruler_owner=str(owner), exit_receipt_sha256=digest(exit_code)))
                    return leases
        elif terminal is not None and terminal != "0":
            save(status, dict(phase="waiting_ruler_recovery", gpu=gpu, ruler=previous,
                              ruler_rows=completed, previous_owner=str(owner), previous_exit=terminal, updated=utc()))
            time.sleep(25)
            continue
        save(status, dict(phase="waiting_ruler_release", gpu=gpu, ruler=previous, ruler_rows=completed,
                          previous_owner=str(owner), previous_exit=terminal, updated=utc()))
        time.sleep(20)


def frozen_dependencies(slot):
    subprocess.run(["sha256sum", "-c", "--quiet", "SOURCE_SHA256SUMS"], cwd=ROOT, check=True)
    dependencies = read(ROOT / "dependencies.json")
    for path, sha in dependencies.items():
        assert digest(path) == sha, path
    current = subprocess.check_output(["git", "-C", str(SGLANG), "rev-parse", "HEAD"], text=True).strip()
    assert current == SGLANG_COMMIT
    device = subprocess.check_output(["nvidia-smi", "-i", str(slot),
        "--query-gpu=uuid,name,driver_version,power.limit,memory.total", "--format=csv,noheader"], text=True).strip()
    assert device.split(",")[0] == DEVICES[slot]
    return dict(device=device, sglang_commit=current, plan_sha256=digest(ROOT / "plan.json"),
                source_sha256=digest(ROOT / "SOURCE_SHA256SUMS"), dependencies_sha256=digest(ROOT / "dependencies.json"))


def child_env(slot, mode, phase, evidence):
    native = mode != "LeapQuant"
    return dict(os.environ, CUDA_VISIBLE_DEVICES=DEVICES[slot], PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1",
                HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
                OPENBLAS_NUM_THREADS="1", CUBLAS_WORKSPACE_CONFIG=":4096:8", TRITON_F32_DEFAULT="ieee",
                PYTHONPATH=f"{STUDY}:{SGLANG}/python", CUDA_HOME=str(CUDA), CC=str(GCC), CXX=str(GXX),
                CUDAHOSTCXX=str(GXX), NVCC_CCBIN=str(GCC), SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK="1",
                PATH=f"{PYTHON.parent}:{CUDA}/bin:{os.environ['PATH']}",
                TABLE1_MODE=mode, TABLE1_PHASE=phase, DUAL_MODEL="gdn", DUAL_ARM="leap",
                STAGE0_MODEL="gdn", STAGE0_SPEC_ON=str(int(native)),
                STAGE0_SPEC_AUDIT=str(int(native and phase == "gate")), STAGE0_SPEC_EVIDENCE=str(evidence),
                RIFT_ARM="F" if mode == "NativeF2048" else ("B" if native else "A"),
                RIFT_ACTION="timing", DUAL_GATE="0")


def wait_for_compute_release(gpu):
    for _ in range(24):
        if device_clear(gpu):
            return
        time.sleep(5)
    raise RuntimeError(f"An active compute process still owns {gpu}")


def run_phase(slot, mode, phase, base, status, leases):
    directory = base / mode / phase
    directory.mkdir(parents=True, exist_ok=True)
    evidence = Path(mkdtemp(prefix="run.", dir=directory))
    filename = "ordinary.py" if mode in ("FP", "I8", "DAMP16") else "run_engine.py"
    argv = [str(PYTHON), "-B", "-u", str(ROOT / "source" / filename), str(slot), mode, phase, str(evidence)]
    wait_for_compute_release(DEVICES[slot])
    with (evidence / "worker.log").open("x") as log:
        with subprocess.Popen(argv, cwd=STUDY, env=child_env(slot, mode, phase, evidence),
                              stdout=log, stderr=subprocess.STDOUT, pass_fds=tuple(x.fileno() for x in leases)) as child:
            save(evidence / "launch.json", dict(argv=argv, pid=child.pid, slot=slot, gpu=DEVICES[slot],
                                                mode=mode, phase=phase, source_sha256=digest(ROOT / "SOURCE_SHA256SUMS"),
                                                started=utc()))
            save(status, dict(phase=phase, mode=mode, slot=slot, gpu=DEVICES[slot], evidence=str(evidence),
                              worker_pid=child.pid, updated=utc()))
            code = child.wait()
    wait_for_compute_release(DEVICES[slot])
    save(evidence / "exit.json", dict(returncode=code, real_popen_wait=True, gpu_compute_released=True,
                                      ended=utc(), log_sha256=digest(evidence / "worker.log")))
    if code or not (evidence / "complete.json").is_file():
        raise RuntimeError(f"Worker failed (rc={code}): {evidence / 'worker.log'}")
    if phase == "gate":
        assert (evidence / "qualified.json").is_file()
        marker = directory / ".admitted"
        marker.write_text(str(evidence) + "\n")
        marker.replace(directory / "admitted")


def has_gate(base, mode):
    marker = base / mode / "gate" / "admitted"
    if not marker.is_file():
        return False
    path = Path(marker.read_text().strip())
    proof = read(path / "qualified.json")
    ended = read(path / "exit.json")
    return (proof["mode"] == mode and ended["returncode"] == 0 and ended["real_popen_wait"]
            and ended["gpu_compute_released"]
            and read(path / "launch.json")["source_sha256"] == digest(ROOT / "SOURCE_SHA256SUMS"))


def open_jobs(slot, mode, protocol):
    pending = []
    for question, seed in jobs_for(slot, mode):
        case = protocol["cases"][question]
        path = unit_path(mode, question, seed)
        if (path / "result.json").is_file():
            verified = verify_unit(path, case, mode, seed, close=True)
            assert verified["gpu"] == DEVICES[slot]
        else:
            assert not (path / "validated.json").exists() and not (path / "score.json").exists()
            pending.append((question, seed))
    return pending


def main(slot):
    base = ROOT / "slots" / str(slot)
    base.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        held_lock(base / "owner.lock", stack)
        owner = Path(mkdtemp(prefix="owner.", dir=base))
        status = base / "current.json"
        save(owner / "identity.json", dict(pid=os.getpid(), slot=slot, gpu=DEVICES[slot], utc=utc()))
        receipts = frozen_dependencies(slot)
        protocol = frozen_inputs()
        assert digest(ROOT / "history.json") == read(ROOT / "plan.json")["history_sha256"]
        save(owner / "runtime.json", receipts)
        leases = acquire_slot(slot, status, stack)
        save(owner / "handoff.json", read(status))
        failures = {}
        f_pending = bool(open_jobs(slot, "NativeF2048", protocol))
        # A separate initial gate for each mode prevents one failed path from blocking other modes.
        order = ("NativeB", "NativeF2048", "FP", "I8", "DAMP16", "LeapQuant")
        for mode in order:
            try:
                needs_reference = mode == "NativeB" and f_pending
                if (needs_reference or open_jobs(slot, mode, protocol)) and not has_gate(base, mode):
                    if mode == "NativeF2048" and not has_gate(base, "NativeB"):
                        raise RuntimeError("Full-history native W16 reference gate has no valid receipt")
                    run_phase(slot, mode, "gate", base, status, leases)
            except Exception:
                failures[mode] = traceback.format_exc()
                save(owner / "failures.json", failures)
        order = MODES if slot == 0 else ("NativeB", "NativeF2048", "LeapQuant", "DAMP16", "I8", "FP")
        for mode in order:
            if mode in failures:
                continue
            try:
                if open_jobs(slot, mode, protocol):
                    assert has_gate(base, mode), mode
                    run_phase(slot, mode, "formal", base, status, leases)
            except Exception:
                failures[mode] = traceback.format_exc()
                save(owner / "failures.json", failures)
        missing = {mode: open_jobs(slot, mode, protocol) for mode in MODES if mode not in failures}
        code = int(bool(failures or any(missing.values())))
        receipt = dict(phase="closed" if not code else "incomplete", returncode=code, failures=sorted(failures),
                       remaining=missing, owner=str(owner), gpu=DEVICES[slot], slot=slot, updated=utc())
        save(status, receipt)
        save(owner / "result.json", receipt)
        return code


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("slot", type=int, choices=(0, 1))
    raise SystemExit(main(parser.parse_args().slot))
