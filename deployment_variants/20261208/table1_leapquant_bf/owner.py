"""Own one assigned GPU and its LeapQuant-B/F gate and formal workers."""

from argparse import ArgumentParser
from collections import Counter
from contextlib import ExitStack
import fcntl
import os
from pathlib import Path
import subprocess
from tempfile import mkdtemp
import time
import traceback

from backend import paths, runtime_env
from common import (ARMS, BUDGET, KDA_RELEASE_SHA256, PROTOCOL_SHA256, PYTHON, QUESTIONS, SEEDS, SGLANG,
                    SGLANG_COMMIT, SOURCE, TARGET_STATE, case_dir, digest, frozen_protocol, physical_receipt,
                    read, save, utc)
from score_case import validate, verify_score


CODEC_SHA256 = "e4929f8ece9eaafb39ba3e4953af3b235015aeaf028a1c382438847720af4fed"
VERIFY_ADAPTER_SHA256 = "c909a9448322e6191fef02cd00089e7e356b8f2fef751e592c613a0c5502aec3"
SGLANG_EXECUTION_FILES = {
    "srt/speculative/eagle_utils.py": "44b88a9ea16b9edae4097e0754b61e991786bcfc70b030dd5fd7dd4499332b08",
    "srt/speculative/eagle_worker_common.py": "7d5bc17da41ad34230dfd76da34024496983eae5453f8b1c650a9f5f924e4934",
    "srt/speculative/eagle_worker_v2.py": "d52ad6a5b2b22a1e356e69f22a11c1dc02827e34f6c70332232d20deacaff009",
    "srt/layers/sampler.py": "78fdd9348ac6fc35696061ecf8e1a992414028dd7cdab47436e5c87bd3f58316",
    "srt/layers/attention/triton_backend.py": "16e2572d15597175e136a04eaee7000d08da0b4fbc3380f8badb8f8250646f09",
    "srt/model_executor/model_runner.py": "b40efe0c7fb87d6f3baf5f9df3e755b9138247f82505183c564b4f8b1bc6663a",
}


def create_plan(model, base, run):
    files = paths(model, base)
    parent = files["table"] / "plan.json"
    original = read(parent)
    reuse = read(run / "reused-B.json")
    assert reuse["model"] == model and reuse["target_state"] == TARGET_STATE
    assert reuse["protocol_sha256"] == PROTOCOL_SHA256[model] == original["protocol_sha256"]
    reused = {(row["question"], row["seed"]) for row in reuse["rows"]}
    assert reused == {(q, s) for q in QUESTIONS for s in (1, 2)} and len(reuse["rows"]) == 60
    assert all(row["arm"] == "B" and row["target_state"] == TARGET_STATE for row in reuse["rows"])
    slots = {}
    for site, slot in original["slots"].items():
        jobs = slot["jobs"]["NativeF2048" if model == "gdn" else "native_f2048"]
        questions = {q for q, _ in jobs}
        assert set(map(tuple, jobs)) == {(q, seed) for q in questions for seed in SEEDS}
        slots[site] = dict(gpu=slot["gpu"], jobs={"B": [[q, s] for q, s in jobs if (q, s) not in reused], "F": jobs})
    assert Counter((q, seed) for slot in slots.values() for q, seed in slot["jobs"]["F"]) == {
        (q, seed): 1 for q in QUESTIONS for seed in SEEDS}
    return dict(model=model, target_state=TARGET_STATE, draft_history={"B": "full", "F": BUDGET},
                protocol_sha256=PROTOCOL_SHA256[model], slots=slots, inherited_plan_sha256=digest(parent),
                reused_B_sha256=digest(run / "reused-B.json"), expected={"B": 90, "F": 90})


def provenance(model, base, run):
    files = paths(model, base)
    subprocess.run(["sha256sum", "-c", "--quiet", "SOURCE_SHA256SUMS"], cwd=SOURCE, check=True)
    if model == "gdn":
        hashes = files["prior"] / "BACKEND_SHA256SUMS"
    else:
        hashes = files["codec"] / "SHA256SUMS"
        assert digest(hashes) == KDA_RELEASE_SHA256
        ordinary_codec = base / ("leapquant-w16-256k-20261204/releases/"
                                 "c15790a411e861b4b0e397ee3407e97d1c4b6007ee4c3cb6d3f1f97859951df1/codec.py")
        assert digest(ordinary_codec) == CODEC_SHA256
    assert digest(hashes) == read(run / "reused-B.json")["source_release_sha256"]
    subprocess.run(["sha256sum", "-c", "--quiet", str(hashes)], cwd=files["codec"], check=True)
    assert digest(files["codec"] / "leap_codec.py") == CODEC_SHA256
    assert digest(files["codec"] / "spec_adapter.py") == VERIFY_ADAPTER_SHA256
    runtime_files = {name: digest(SGLANG / "python/sglang" / name) for name in SGLANG_EXECUTION_FILES}
    assert runtime_files == SGLANG_EXECUTION_FILES
    commit = None
    if (SGLANG / ".git").exists():
        commit = subprocess.check_output(["git", "-C", str(SGLANG), "rev-parse", "HEAD"], text=True).strip()
        assert commit == SGLANG_COMMIT
    return dict(sglang_commit=commit, package_sha256=digest(SOURCE / "SOURCE_SHA256SUMS"),
                release_sha256=digest(hashes), target_state=TARGET_STATE,
                selection={p.name: digest(p) for p in files["selection"].glob("*.py")},
                protocol_sha256=digest(files["protocol"]), codec_sha256=CODEC_SHA256,
                verifier_sha256=VERIFY_ADAPTER_SHA256, sglang_execution_sha256=runtime_files)


def compute(gpu):
    rows = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"], text=True)
    return [row.split(",", 1)[1].strip() for row in rows.splitlines() if row.split(",", 1)[0] == gpu]


def lease_paths(model, base, site):
    if model == "kda":
        return [base / "ops/gpu-check.lock"]
    lane = "gdn" if site == "0" else "kda"
    return [base / "run" / f"{lane}.gpu.lock", paths(model, base)["codec"] / f"{lane}.lock"]


def wait_idle(model, base, site, gpu, status):
    while True:
        leases = ExitStack()
        try:
            locks = [leases.enter_context(path.open("a")) for path in lease_paths(model, base, site)]
            for lock in locks:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            pids = compute(gpu)
            if not pids:
                return leases, [lock.fileno() for lock in locks]
        except BlockingIOError:
            pids = compute(gpu)
        leases.close()
        save(status, dict(phase="waiting_for_gpu", gpu=gpu, site=site, current_compute_pids=pids, updated=utc()))
        time.sleep(20)


def reuse_compatible(model, run, manifest):
    def flags(args):
        values = list(args)
        pos = values.index("--port") + 1
        values[pos] = "<port>"
        if model == "kda":
            for key in ("--model-path", "--speculative-draft-model-path"):
                values[values.index(key) + 1] = f"<{key}>"
        return values

    archived = read(run / "reused-B.json")["workers"]
    if model == "gdn":
        archived = [row for row in archived if row["gpu"] == manifest["gpu"]]
    assert archived and all(flags(row["argv"]) == flags(manifest["argv"]) for row in archived), "Archived B launch differs"


def admissible(lane, arm, plan, source_sha):
    file = lane / f"admitted-{arm}.json"
    if not file.is_file():
        return False
    d = read(file)
    attempt = Path(d["attempt"])
    return (d["package_sha256"] == source_sha and d["plan_sha256"] == digest(plan)
            and read(attempt / "exit.json")["returncode"] == 0
            and read(attempt / "exit.json")["exact_process_gone_gpu_released"]
            and read(attempt / "qualified.json")["passed"]
            and d["qualified_sha256"] == digest(attempt / "qualified.json"))


def new_worker(model, base, run, lane, site, gpu, arm, phase, lock_fds, package):
    assert not compute(gpu)
    attempt = Path(mkdtemp(prefix=f"{arm}.{phase}.", dir=lane / "attempts"))
    env = runtime_env(model, base)
    port = (34721 + int(site)) if model == "gdn" else 34723
    env.update(LQ_MODEL=model, LQ_BASE=str(base), LQ_RUN=str(run), LQ_SITE=site, LQ_ARM=arm,
               LQ_PHASE=phase, LQ_ATTEMPT=str(attempt), LQ_PORT=str(port), CUDA_VISIBLE_DEVICES=gpu)
    argv = [str(PYTHON), "-B", "-u", str(SOURCE / "worker.py")]
    keep = dict(site=site, model=model, phase=phase, arm=arm, gpu=gpu, attempt=str(attempt),
                package_sha256=package, target_state=TARGET_STATE, updated=utc())
    cwd = base if model == "gdn" else base / "source/gpu2"
    with (attempt / "worker.log").open("x") as log:
        with subprocess.Popen(argv, env=env, cwd=cwd, stdout=log, stderr=subprocess.STDOUT, pass_fds=tuple(lock_fds)) as child:
            save(attempt / "launch.json", dict(keep, pid=child.pid, argv=argv))
            save(lane / "status.json", dict(keep, pid=child.pid))
            code = child.wait()
    # The worker has been reaped by this process. Wait for its engine to release
    # GPU memory before launching a different arm on the same device.
    deadline = time.monotonic() + 120
    while compute(gpu) and time.monotonic() < deadline:
        time.sleep(2)
    released = not compute(gpu)
    save(attempt / "exit.json", dict(returncode=code, true_popen_wait=True, exact_process_gone_gpu_released=released,
                                    ended=utc(), log_sha256=digest(attempt / "worker.log")))
    if code or not released or not (attempt / "complete.json").is_file():
        raise RuntimeError(f"{site} {arm} {phase} failed with exit {code} (GPU released: {released}) at {attempt}")
    assert read(attempt / "qualified.json")["passed"]
    physical_receipt(model, read(attempt / "physical.json"))
    if phase == "gate":
        if arm == "B":
            reuse_compatible(model, run, read(attempt / "manifest.json"))
        save(lane / f"admitted-{arm}.json", dict(attempt=str(attempt), package_sha256=package,
                                                 qualified_sha256=digest(attempt / "qualified.json"),
                                                 plan_sha256=digest(run / "plan.json")))
    return attempt


def progress(model, base, run, site):
    lane = run / "sites" / site
    protocol = frozen_protocol(model, paths(model, base)["protocol"])
    plan = read(run / "plan.json")
    result = {"site": site, "target_state": TARGET_STATE, "arms": {}}
    if (lane / "status.json").is_file():
        result["status"] = read(lane / "status.json")
    for arm in ARMS:
        jobs = plan["slots"][site]["jobs"][arm]
        rows = []
        for q, seed in jobs:
            path = case_dir(run, site, arm, q, seed)
            if (path / "score.json").is_file():
                _, seal = validate(path, protocol, model, site, arm, q, seed)
                rows.append(verify_score(path, seal))
        result["arms"][arm] = dict(scored=len(rows), correct=sum(row["correct"] for row in rows), expected=len(jobs),
                                  gate=(lane / f"admitted-{arm}.json").is_file())
    return result


def run_site(model, base, run, site, gate_only):
    lane = run / "sites" / site
    (lane / "attempts").mkdir(parents=True, exist_ok=True)
    with (lane / "owner.lock").open("a") as own:
        fcntl.flock(own, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = lane / "status.json"
        try:
            plan_path = run / "plan.json"
            plan = read(plan_path)
            assert plan == create_plan(model, base, run)
            gpu = plan["slots"][site]["gpu"]
            devices = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid,name", "--format=csv,noheader"], text=True)
            assert any(gpu == row.split(",", 1)[0] and "4090" in row for row in devices.splitlines())
            evidence = provenance(model, base, run)
            save(lane / "provenance.json", evidence)
            package = evidence["package_sha256"]
            leases, fds = wait_idle(model, base, site, gpu, state)
            with leases:
                for arm in ARMS:
                    if not admissible(lane, arm, plan_path, package):
                        new_worker(model, base, run, lane, site, gpu, arm, "gate", fds, package)
                if not gate_only:
                    for arm in ARMS:
                        jobs = plan["slots"][site]["jobs"][arm]
                        if any(not (case_dir(run, site, arm, q, s) / "score.json").is_file() for q, s in jobs):
                            new_worker(model, base, run, lane, site, gpu, arm, "formal", fds, package)
            status = progress(model, base, run, site)
            if not gate_only:
                assert all(arm["scored"] == arm["expected"] for arm in status["arms"].values())
            save(state, dict(phase="qualified" if gate_only else "closed", site=site, gpu=gpu,
                             target_state=TARGET_STATE, arms=status["arms"], updated=utc()))
        except Exception as error:
            save(state, dict(phase="failed", site=site, target_state=TARGET_STATE, error=str(error), updated=utc()))
            traceback.print_exc()
            raise


def main():
    import json

    parser = ArgumentParser()
    parser.add_argument("command", choices=("plan", "gate", "run", "status"))
    parser.add_argument("model", choices=("gdn", "kda"))
    parser.add_argument("base", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("site", nargs="?")
    args = parser.parse_args()
    if args.command == "plan":
        plan = create_plan(args.model, args.base, args.run)
        path = args.run / "plan.json"
        if path.exists():
            assert read(path) == plan
        else:
            save(path, plan)
        print({"model": args.model, "new": {arm: sum(len(slot["jobs"][arm]) for slot in plan["slots"].values()) for arm in ARMS}})
    elif args.command == "status":
        print(json.dumps(progress(args.model, args.base, args.run, args.site), ensure_ascii=False))
    else:
        run_site(args.model, args.base, args.run, args.site, args.command == "gate")


if __name__ == "__main__":
    main()
