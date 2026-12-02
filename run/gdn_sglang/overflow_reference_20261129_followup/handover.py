"""Run a read-only numerical diagnostic between completed GDN requests."""
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
ROOT = BASE.parents[1]
sys.path.insert(0, str(ROOT))
from kda_handover import can_lock, request_is_held, utc
from study import digest, read, save_json

ORIGINAL = BASE / "continuation_20261129"
FORMAL = BASE / "endpoints/formal"


def receive_gpu(gpu):
    plan = read(BASE / "endpoint_protocol.json")
    assert digest(BASE / "endpoint_protocol.json") == "5c3ba4abedf8f060f65b4c2b5627db6aa1f4268761645833c609b5059f16c152"
    failures = {read(p)["unit"] for p in (ORIGINAL / "failures").glob("*.json")}
    units = [FORMAL / q / str(s) / m for s in plan["historical_seeds"] for q in plan["cases"]
             for m in plan["formal_methods"] if f"{q}/{s}/{m}" not in failures]
    while not can_lock(gpu):
        held = [u for u in units if request_is_held(u)]
        if not held or not (held[0] / "start.json").is_file():
            time.sleep(1)
            continue
        assert len(held) == 1, held
        origin = held[0]
        start = read(origin / "start.json")
        assert start["runtime"]["backend_id"] == "e66eec8e7a77b2ed57c593ed3d0e2e27275501e23dfb70116a9971e6b3201983"
        remaining = [u for u in units[units.index(origin)+1:] if not (u / "validated.json").is_file()]
        if not remaining:
            fcntl.flock(gpu, fcntl.LOCK_EX)
            return
        target = remaining[0]
        target.mkdir(exist_ok=True, parents=True)
        with (target / "worker.lock").open("a+") as fence:
            if not can_lock(fence) or (target / "start.json").is_file():
                time.sleep(1)
                continue
            record = dict(current=str(origin.relative_to(FORMAL)), next=str(target.relative_to(FORMAL)),
                          start_sha256=digest(origin / "start.json"), requested=utc())
            save_json(HERE / "handoff_requested.json", record)
            fcntl.flock(gpu, fcntl.LOCK_EX)
            assert not (target / "start.json").exists() and not request_is_held(origin)
            if (origin / "validated.json").is_file():
                seal = read(origin / "validated.json")
                assert seal["sha256"] == digest(origin / "result.json") == read(origin / "score.json")["result_sha256"]
                record.update(validated_sha256=seal["sha256"], tokens=seal["token_count"], finish=seal["finish"])
            else:
                receipt, = [read(p) for p in (ORIGINAL / "failures").glob("*.json")
                            if read(p)["unit"] == record["current"]]
                assert receipt["status"] == "nonfinite_logits_unscored" and receipt["start_sha256"] == record["start_sha256"]
                record.update(numeric_failure=receipt)
            save_json(HERE / "released.json", dict(record, received=utc()))
            return
    assert not any(request_is_held(u) for u in units)
    save_json(HERE / "released.json", dict(received=utc(), already_idle=True))


def main():
    with (HERE / "handover.lock").open("a+") as owner:
        if not can_lock(owner) or (HERE / "restore_requested.json").exists():
            raise RuntimeError("Duplicate handover")
        with (ROOT / "run/gdn.gpu.lock").open("a+") as gpu:
            receive_gpu(gpu)
            results = {}
            try:
                for case in ("random", "selected"):
                    with (HERE / (case + "_worker.log")).open("xb") as log:
                        run = subprocess.run(["bash", "gdn_sglang.sh", case], cwd=HERE, stdout=log,
                                             stderr=subprocess.STDOUT, pass_fds=(gpu.fileno(),))
                    results[case] = dict(returncode=run.returncode, utc=utc())
                    save_json(HERE / "worker_exits.json", results)
                    if run.returncode:
                        break
            except Exception as exc:
                save_json(HERE / "diagnostic_error.json", dict(error=repr(exc), utc=utc()))
            save_json(HERE / "restore_requested.json", dict(utc=utc(), results=results))
        os.chdir(ROOT)
        os.execv(sys.executable, [sys.executable, "-u", "-B", str(ORIGINAL / "continue_formal.py")])


if __name__ == "__main__":
    main()
