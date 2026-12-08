"""Resume a fixed one-GPU RULER matrix through independently closed attempts."""
from argparse import ArgumentParser
from datetime import datetime, timezone
import os
from pathlib import Path
import subprocess
import sys
from tempfile import mkdtemp

from common import BUDGETS, MODELS, POLICIES, ROOT, case_path, dataset, hash_file, load, save, validate


def utc():
    return datetime.now(timezone.utc).isoformat()


def free(gpu):
    query = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"], text=True)
    return not any(line.split(",")[0].strip() == gpu for line in query.splitlines())


def run(model, device, budget, policy, phase, block, route):
    attempts = ROOT / "attempts" / model / str(budget) / policy / phase / str(block)
    attempts.mkdir(parents=True, exist_ok=True)
    if not free(device["uuid"]):
        raise RuntimeError(f"GPU {device['uuid']} is occupied before {model} {policy}{budget} {phase}")
    current = Path(mkdtemp(prefix="run-", dir=attempts))
    env = dict(os.environ, RULER_MODEL=model, RULER_ROOT=str(ROOT), RULER_PHASE=phase,
               STAGE0_SPEC_EVIDENCE=str(current), DRAFT_KV_POLICY=policy,
               DRAFT_KV_BUDGET=str(budget), RIFT_ARM=policy, RULER_PORT=str(device["port"]),
               DUAL_MODEL=model, DUAL_ARM="rift", STAGE0_MODEL=model, STAGE0_SPEC_ON="1",
               STAGE0_SPEC_AUDIT="1" if phase == "audit" else "0",
               DUAL_GATE="1" if phase == "audit" else "0",
               RIFT_ACTION="gate" if phase == "audit" else "timing")
    started = utc()
    argv = [sys.executable, "-B", "-u", str(ROOT / "source/worker.py"), phase, str(block)]
    with (current / "worker.log").open("wb") as log:
        process = subprocess.Popen(argv, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        save(route, dict(active=True, pid=process.pid, model=model, budget=budget, policy=policy,
                         phase=phase, block=block, attempt=str(current), started=started, argv=argv))
        rc = process.wait()
    facts = dict(returncode=rc, started=started, closed=utc(), pid=process.pid)
    if rc == 0 and not (current / "complete.json").is_file():
        facts["failure"] = "Missing durable completion receipt from successful worker"
    save(current / "exit.json", facts)
    closed = rc == 0 and "failure" not in facts
    return current, closed


def audit_path(model, budget):
    return ROOT / "qualification" / model / f"{budget}.json"


def audit(model, device, budget, route, protocol):
    path = audit_path(model, budget)
    if path.is_file():
        old = load(path)
        if old["protocol_sha256"] == protocol and old["gpu_uuid"] == device["uuid"]:
            for policy in POLICIES:
                parent_ok = old["arms"][policy]
                base = ROOT / parent_ok["attempt"]
                assert hash_file(base / "exit.json") == parent_ok["exit_sha256"]
                for name, expected in parent_ok["requests"].items():
                    assert hash_file(base / "requests" / name / "result.json") == expected
            return True
    runs = {}
    for policy in POLICIES:
        attempt, closed = run(model, device, budget, policy, "audit", 0, route)
        if not closed:
            print(f"AUDIT-FAILED {model} {policy}{budget} {attempt}", flush=True)
            return False
        runs[policy] = attempt
    observations = {p: load(a / "requests/ruler-000/result.json") for p,a in runs.items()}
    digests = {p: row["audit"]["initial_selection_sha256"] for p,row in observations.items()}
    assert len(set(digests.values())) == 1 and all(digests.values()), digests
    for p, row in observations.items():
        assert row["gpu_uuid"] == device["uuid"] and row["protocol_sha256"] == protocol
        assert row["refresh"]["initial"] == 1
    save(path, dict(model=model, budget=budget, gpu_uuid=device["uuid"], protocol_sha256=protocol,
                    initial_selection_sha256=digests["D"], passed=True, completed=utc(),
                    arms={p:dict(attempt=str(a.relative_to(ROOT)),
                                 exit_sha256=hash_file(a / "exit.json"),
                                 requests=load(a / "complete.json")["cases"]) for p,a in runs.items()}))
    return True


def pending(model, budget, policy, questions, protocol, gpu):
    for case in questions:
        try:
            validate(case_path(model, budget, policy, case["id"]) / "result.json",
                     model, budget, policy, case, protocol, gpu)
        except (OSError, KeyError, ValueError, AssertionError, TypeError):
            yield case["id"]


def main():
    parser = ArgumentParser()
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--budgets", type=int, choices=BUDGETS, nargs="+")
    opts = parser.parse_args()
    model = opts.model
    config = load(ROOT / "config.json")
    device = config["models"][model]
    assert os.environ["CUDA_VISIBLE_DEVICES"] == device["uuid"]
    route = ROOT / "controls" / model / "current.json"
    protocol = hash_file(ROOT / "protocol.json")
    _, _, cases = dataset(model)
    group = config["schedule"]["cases_per_block"]
    errors = []
    try:
        for budget in opts.budgets or BUDGETS:
            if not audit(model, device, budget, route, protocol):
                errors.append(dict(phase="audit", budget=budget))
                # Long-context resource failure on the first (small) budget
                # needs a diagnosed restart, not repeating the same failure.
                break
            if opts.audit_only:
                continue
            for block, offset in enumerate(range(0, len(cases), group)):
                order = POLICIES if block % 2 == 0 else POLICIES[::-1]
                questions = list(cases.values())[offset:offset+group]
                for policy in order:
                    missing = list(pending(model, budget, policy, questions, protocol, device["uuid"]))
                    if not missing:
                        continue
                    _, closed = run(model, device, budget, policy, "formal", block, route)
                    remaining = list(pending(model, budget, policy, questions, protocol, device["uuid"]))
                    if not closed or remaining:
                        errors.append(dict(phase="formal", budget=budget, policy=policy, block=block,
                                           missing=remaining, owned_exit_pass=closed))
            print(f"BUDGET-CLOSED {model} {budget} failed={any(x['budget']==budget for x in errors)}", flush=True)
    except Exception as error:
        errors.append(dict(phase="driver", error=repr(error)))
        raise
    finally:
        save(route, dict(active=False, model=model, closed=utc(), errors=errors, audit_only=opts.audit_only))
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
