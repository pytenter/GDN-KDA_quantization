"""One resumable owner for the supplemental failure cohort on each rental."""
import argparse
from pathlib import Path
import os
import subprocess
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
ROOT = Path("/srv/recurrent-rental/gdn-three-20261202")
sys.path.insert(0, str(ROOT / "ops"))
from bootstrap import command, environment
from common_fleet import MACHINES, SLOT, digest, link, locked, now, read, write

WORK = ROOT / "supplemental-row-ls-20261203"
DATA = WORK / "results"
XFER = ROOT / "transport/row-ls-20261203"
PUB = XFER / "from-gpu"
PLAN = read(HERE / "plan.json")


def status(phase, **fields):
    write(PUB / "status.json", dict(utc=now(), phase=phase, **fields), replace=True)


def verify_unit(row, slot):
    unit = DATA / "endpoints/formal" / row["question"] / str(row["seed"]) / row["method"]
    if not (unit / "score.json").is_file():
        return None
    start, result, seal, score = (read(unit / n) for n in ("start.json", "result.json", "validated.json", "score.json"))
    sha = digest(unit / "result.json")
    assert sha == seal["sha256"] == score["result_sha256"]
    assert [score["method"], score["question_id"], score["seed"]] == [row["method"], row["question"], row["seed"]]
    assert start["runtime"]["backend_id"] == result["runtime"]["backend_id"]
    assert result["runtime"]["gpu"] == MACHINES[slot]["uuid"]
    assert result["runtime"]["qualification_sha256"] == digest(DATA / "qualification/passed.json")
    assert seal["protocol_sha256"] == PLAN["parent_protocol"] and result["cap"] == 81920
    assert score["tokens"] == len(result["output_ids"]) == result["writes_per_layer"]
    assert result["next_reads_per_layer"] == score["tokens"] - 1
    for name in ("start.json", "result.json", "validated.json", "score.json"):
        link(unit / name, PUB / "units" / row["question"] / str(row["seed"]) / row["method"] / name)
    return dict(result_sha256=sha, score_sha256=digest(unit / "score.json"), backend=result["runtime"]["backend_id"],
                tokens=score["tokens"], end=score["finish"], correct=score["correct"])


def stage(slot, row, owner):
    key = "qualification" if row is None else f"{row['question']}_s{row['seed']}_{row['method']}"
    receipt = PUB / "exits" / (key + ".json")
    if receipt.is_file():
        proof = read(receipt)
        if proof["returncode"] != 0:
            if row and row["stage"] == "followup" and proof.get("nonfinite_logits"):
                return
            raise RuntimeError(f"Earlier {key} failure is preserved")
        if row:
            assert proof["result"] == verify_unit(row, slot)
        else:
            assert proof["qualification_sha256"] == digest(DATA / "qualification/passed.json")
        return
    logs = WORK / "logs"
    logs.mkdir(exist_ok=True)
    logfile = logs / (key + ".log")
    if logfile.exists():
        raise RuntimeError(f"Existing unclosed attempt for {key}: {logfile}")
    args = ["qualify"] if row is None else ["generate", "--question", str(int(row["question"][-2:])),
                                            "--seed", str(row["seed"]), "--mask", row["mask"]]
    cmd = command(HERE / "gpu.py", *args)
    started = now()
    with logfile.open("xb") as log:
        proc = subprocess.Popen(cmd, cwd=SLOT, env=dict(environment(), GDN_SUPPLEMENT_SLOT=slot),
                                stdout=log, stderr=subprocess.STDOUT, pass_fds=(owner.fileno(),))
        while proc.poll() is None:
            live = {}
            if row:
                unit = DATA / "endpoints/formal" / row["question"] / str(row["seed"]) / row["method"]
                live = read(unit / "progress.json") or {}
            status("qualifying" if row is None else row["stage"], unit=key, pid=proc.pid, **live)
            try:
                proc.wait(timeout=12)
            except subprocess.TimeoutExpired:
                pass
    record = dict(slot=slot, gpu=MACHINES[slot]["uuid"], started=started, ended=now(),
                  pid=proc.pid, returncode=proc.returncode, log_sha256=digest(logfile),
                  plan_sha256=digest(HERE / "plan.json"))
    if proc.returncode == 0 and row is None:
        for name in ("positions.json", "passed.json"):
            link(DATA / "qualification" / name, PUB / "qualification" / name)
        record["qualification_sha256"] = digest(DATA / "qualification/passed.json")
    elif proc.returncode == 0:
        record["result"] = verify_unit(row, slot)
        if not record["result"]:
            raise RuntimeError(f"{key} exited without a scored result")
    else:
        tail = logfile.read_text(errors="replace").splitlines()[-80:]
        record["nonfinite_logits"] = bool(row and any("FloatingPointError:" in line and row["mask"] in line for line in tail))
        record["tail"] = tail
    write(receipt, record)
    if proc.returncode and not (row and row["stage"] == "followup" and record["nonfinite_logits"]):
        raise RuntimeError(f"{key} exited {proc.returncode}; see {logfile}")


def guarded(slot, rows, include_qualification=False):
    # The previous manager owns this exact lease for its whole GPU phase.
    status("waiting_for_original_gpu_owner")
    with locked(ROOT / "ops/gpu.lock", blocking=True) as owner:
        assert read(ROOT / "transport/out/readouts/complete.json")["gpu"] == MACHINES[slot]["uuid"]
        if include_qualification:
            stage(slot, None, owner)
        for row in rows:
            stage(slot, row, owner)


def main(slot):
    for part in (PUB, XFER / "to-gpu", DATA):
        part.mkdir(parents=True, exist_ok=True)
    with locked(WORK / "worker.lock"):
        for name, sha in read(HERE / "manifest.json").items():
            assert digest(HERE / name) == sha
        assert read(ROOT / "ops/ready.json")["gpu"] == MACHINES[slot]["uuid"]
        plan_rows = [r for r in PLAN["rows"] if r["slot"] == slot]
        guarded(slot, [r for r in plan_rows if r["stage"] == "pilot"], include_qualification=True)
        status("waiting_for_both_Q10_scores")
        while not (XFER / "to-gpu/pilot-gate.json").is_file():
            if (XFER / "to-gpu/hold.json").exists():
                status("followup_held", reason=read(XFER / "to-gpu/hold.json"))
                return
            time.sleep(10)
        gate = read(XFER / "to-gpu/pilot-gate.json")
        assert gate["plan_sha256"] == digest(HERE / "plan.json")
        expected = {(r["method"], r["slot"]) for r in PLAN["rows"] if r["stage"] == "pilot"}
        assert {(r["method"], r["slot"]) for r in gate["passed"]} == expected
        write(DATA / "pilot-gate.json", gate)
        guarded(slot, [r for r in plan_rows if r["stage"] == "followup"])
        write(PUB / "finished.json", dict(slot=slot, gpu=MACHINES[slot]["uuid"], jobs=len(plan_rows),
                                          gate_sha256=digest(DATA / "pilot-gate.json"), utc=now()))
        status("finished")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("slot", choices=tuple(MACHINES))
    slot = parser.parse_args().slot
    try:
        main(slot)
    except Exception:
        status("incident", detail=traceback.format_exc())
        raise
