"""Own a GPU lease, launch Python workers, and preserve every attempt."""
from argparse import ArgumentParser
from contextlib import ExitStack
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import mkdtemp
import time

from protocol import DATASETS, digest, read, save, slot_cases, table_paths, utc


SOURCE = Path(__file__).resolve().parent
INTERPRETER = (Path(os.environ.get("RECURRENT_STUDY_RUNTIME", "/srv/recurrent-assets/.conda/envs/ling-sglang-aime26")) / "bin/python")
KDA_ORDINARY = "run/ling_kda_256k_ordinary_s123_20261205/source"
RUN_ORDER = {
    "0": (1, 5, 6, 4, 2, 3), "1": (5, 6, 1, 4, 3, 2),
    "a": (1, 2, 3, 4, 5, 6), "b": (5, 6, 4, 1, 3, 2), "c": (4, 3, 2, 1, 5, 6),
}


def verified_setup(model, base, site):
    table, release, frozen = table_paths(model, base)
    lock = frozen / "TABLE1_CONFIG.lock.json"
    spec = importlib.util.spec_from_file_location("verify_table", frozen / "verify_frozen.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    proof = module.verify(model, base, lock)
    plan = read(table / "plan.json")
    gpu = plan["slots"][site]["gpu"]
    sys.path.insert(0, str(release))
    from backend import runtime_env
    from owner import compute, lease_paths
    return table, release, proof, gpu, runtime_env, compute, lease_paths


def worker_env(args, env, attempt, gpu, task, mode, gate):
    env = dict(env, CUDA_VISIBLE_DEVICES=gpu, BENCH_MODEL=args.model, BENCH_SITE=args.site, BENCH_TASK=task,
               BENCH_BASE=str(args.base), BENCH_RUN=str(args.run), BENCH_ATTEMPT=str(attempt),
               BENCH_MODE=str(mode), BENCH_GATE=str(int(gate)))
    if args.model == "kda" and mode <= 4:
        base = args.base
        imports = [base / KDA_ORDINARY]
        releases = {
            1: base / "fp-state-256k-canonical60-20261204/releases/26049c8a47ed15e3e33d9daf7518646f73debf70abae4b7616b51dae616dc922",
            4: base / "leapquant-w16-256k-20261204/releases/c15790a411e861b4b0e397ee3407e97d1c4b6007ee4c3cb6d3f1f97859951df1",
        }
        if mode in releases:
            imports += [releases[mode]]
        imports += [base / "ops/ada", base / "source/stage0-w16-20261203/software/d5a8d98d82bda0c27760a791c9a1d36caa29bedd0169621f84bc292f5aa64745"]
        env.update(PYTHONPATH=":".join(map(str, imports)) + ":" + env["PYTHONPATH"],
                   LING720_MODE=("fp", "r128", "damp16", "leap")[mode-1], LING720_SLOT=args.site,
                   LING720_ROUND="1", LING_DEPLOY_ROOT=str(base), STAGE0_MODEL="kda", STAGE0_UUID=gpu,
                   STAGE0_PARENT=str(base/"source/gpu2"), STAGE0_SPEC_EVIDENCE=str(attempt),
                   RIFT_ARM="A", STAGE0_SPEC_ON="0", STAGE0_SPEC_AUDIT="0", RIFT_ACTION="formal",
                   DUAL_GATE="0", LING720_GATE_ONLY="0", FLA_DISABLE_BACKEND_DISPATCH="1", FLA_FLASH_KDA="0", FLA_TILELANG="0")
    return env


def owned_attempt(args, env, lane, gpu, task, mode, gate, lease_fds, compute):
    assert not compute(gpu)
    attempt = Path(mkdtemp(prefix=f"{task}.{mode}.{'gate' if gate else 'formal'}.", dir=lane / "attempts"))
    argv = [str(INTERPRETER), "-B", "-u", str(SOURCE / "runner.py")]
    env = worker_env(args, env, attempt, gpu, task, mode, gate)
    scope = dict(task=task, mode=mode, gate=gate, attempt=str(attempt), gpu_uuid=gpu, time=utc())
    cwd = args.base if args.model == "gdn" else args.base / "source/gpu2"
    with (attempt / "worker.log").open("x") as log:
        with subprocess.Popen(argv, env=env, cwd=cwd, stdout=log, stderr=subprocess.STDOUT,
                              pass_fds=lease_fds) as child:
            save(attempt / "launch.json", dict(scope, pid=child.pid, argv=argv), exclusive=True)
            save(lane / "status.json", dict(scope, phase="active", pid=child.pid))
            code = child.wait()
    deadline = time.monotonic() + 120
    while compute(gpu) and time.monotonic() < deadline:
        time.sleep(2)
    released = not compute(gpu)
    save(attempt / "exit.json", dict(returncode=code, gpu_released=released, actual_popen_wait=True,
                                    log_sha256=digest(attempt / "worker.log"), time=utc()), exclusive=True)
    if not released:
        raise RuntimeError(f"Owned worker {attempt} exited but GPU is still active")
    marker = attempt / ("qualified.json" if gate else "complete.json")
    if code or not marker.is_file():
        print("FAILED", scope, "exit", code, flush=True)
        return None
    return attempt


def check_gate(path, gpu):
    if not path.exists():
        return False
    start = read(path)
    attempt = Path(start["attempt"])
    receipt = attempt / "qualified.json"
    assert start["gpu_uuid"] == gpu and digest(receipt) == start["qualified_sha256"]
    assert read(receipt)["passed"] and read(attempt / "exit.json")["returncode"] == 0
    return True


def run_lane(args):
    assert args.base.is_absolute() and args.run.is_absolute()
    lane = args.run / "sites" / args.site
    (lane / "attempts").mkdir(parents=True, exist_ok=True)
    table, release, proof, gpu, environment, compute, paths = verified_setup(args.model, args.base, args.site)
    env = environment(args.model, args.base)
    status = lane / "status.json"
    with ExitStack() as stack:
        own = stack.enter_context((lane / "owner.lock").open("a"))
        fcntl.flock(own, fcntl.LOCK_EX | fcntl.LOCK_NB)
        save(lane / "provenance.json", dict(table=str(table), release=str(release), verified=proof, gpu_uuid=gpu,
                                           pid=os.getpid(), source_hashes={p.name:digest(p) for p in SOURCE.glob("*.py")}))
        fds = []
        for path in paths(args.model, args.base, args.site):
            lease = stack.enter_context(path.open("a"))
            save(status, dict(phase="waiting_for_gpu", gpu_uuid=gpu, time=utc()))
            fcntl.flock(lease, fcntl.LOCK_EX)
            fds.append(lease.fileno())
        if compute(gpu):
            raise RuntimeError(f"GPU active outside the shared lease: {compute(gpu)}")
        failures = []
        for task in args.tasks:
            plan = args.run / "data" / f"{args.model}-{task}.json"
            while not plan.is_file():
                save(status, dict(phase="waiting_for_frozen_input", task=task, time=utc()))
                time.sleep(30)
            cases = slot_cases(args.model, args.site, read(plan)["cases"])
            order = args.configs or RUN_ORDER[args.site]
            for mode in order:
                if args.model == "kda" and mode >= 5:
                    for gate_mode in range(5, mode + 1):
                        arm = ("B", "F")[gate_mode-5]
                        path = lane / f"admitted-{arm}.json"
                        if not check_gate(path, gpu):
                            proof_attempt = owned_attempt(args, env, lane, gpu, "gpqa", gate_mode, True, tuple(fds), compute)
                            if proof_attempt is None:
                                failures.append((task, mode, f"{arm} qualification"))
                                break
                            save(path, dict(attempt=str(proof_attempt), gpu_uuid=gpu,
                                            qualified_sha256=digest(proof_attempt / "qualified.json")), exclusive=True)
                    else:
                        proof_attempt = True
                    if proof_attempt is None:
                        continue
                destination = args.run / "cases" / args.model / task / str(mode)
                expected = "score.json" if task == "gpqa" else "result.json"
                if all((destination / row["id"] / "1" / expected).is_file() for row in cases):
                    continue
                attempt = owned_attempt(args, env, lane, gpu, task, mode, False, tuple(fds), compute)
                if attempt is None:
                    failures.append((task, mode, "generation"))
        save(status, dict(phase="incomplete" if failures else "generation_closed", failures=failures, time=utc()))
        return int(bool(failures))


def main():
    parser = ArgumentParser()
    parser.add_argument("model", choices=("gdn", "kda"))
    parser.add_argument("base", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("site", choices=tuple(RUN_ORDER))
    parser.add_argument("--tasks", nargs="+", choices=tuple(DATASETS), default=list(DATASETS))
    parser.add_argument("--configs", nargs="+", type=int, choices=range(1, 7))
    args = parser.parse_args()
    os.umask(0o077)
    sys.exit(run_lane(args))


if __name__ == "__main__":
    main()
