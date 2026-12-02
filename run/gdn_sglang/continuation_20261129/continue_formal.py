"""Continue the frozen GDN panel after a request produces nonfinite logits."""
import fcntl
import hashlib
import itertools
import json
import os
import re
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path


OUT = Path(__file__).resolve().parent
BASE = OUT.parent
ROOT = BASE.parents[1]
FORMAL = BASE / "endpoints/formal"
OLD = BASE / "incidents/20261129_q10_s1_H_row_c_16"
PROTOCOL = "5c3ba4abedf8f060f65b4c2b5627db6aa1f4268761645833c609b5059f16c152"
BACKEND = "e66eec8e7a77b2ed57c593ed3d0e2e27275501e23dfb70116a9971e6b3201983"


def load(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def publish(path, obj):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as handle:
        try:
            json.dump(obj, handle, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
            os.link(handle.name, path)
        finally:
            os.unlink(handle.name)


def invalid_logits(log):
    lines = log.read_text(errors="replace").rstrip().splitlines()
    match = re.fullmatch(r"(?:\[rank0\]: )?FloatingPointError: \('([A-Za-z0-9_]+)', (\d+)\)", lines[-1]) if lines else None
    if not match or not any("if not torch.isfinite(logits).all():raise FloatingPointError" in line for line in lines[-5:]):
        raise RuntimeError("Worker stopped for a different reason. See " + str(log))
    return match.group(1), int(match.group(2))


def record_failure(unit, log, returncode, failures):
    label, tokens = invalid_logits(log)
    question, seed, method = unit.relative_to(FORMAL).parts
    start = load(unit / "start.json")
    assert (method, question, int(seed), "formal") == (label, start["question"], start["seed"], start["scope"])
    assert start["method"] == label and start["protocol_sha256"] == PROTOCOL and start["runtime"]["backend_id"] == BACKEND
    assert not any((unit / name).exists() for name in ("result.json", "score.json", "validated.json"))
    progress = unit / "progress.json"
    sample = load(progress) if progress.is_file() else {"tokens": 0}
    assert 0 <= tokens < start["cap"] and 0 <= tokens - sample["tokens"] < 256
    receipt = OUT / "failures" / (question + "_s" + seed + "_" + method + ".json")
    details = dict(status="nonfinite_logits_unscored", unit=str(unit.relative_to(FORMAL)), tokens=tokens,
                   backend=BACKEND, protocol=PROTOCOL, start_utc=start["start_utc"], last_progress=sample,
                   start_sha256=digest(unit / "start.json"), log=str(log.relative_to(ROOT)),
                   log_sha256=digest(log), log_last_write_utc=datetime.fromtimestamp(log.stat().st_mtime, timezone.utc).isoformat(),
                   observed_returncode=returncode)
    if receipt.exists():
        assert load(receipt) == details
    else:
        publish(receipt, details)
    failures.add(unit)
    print("Retained numeric failure", details["unit"], tokens, flush=True)


def next_batch(plan, seed, failures):
    def remaining(question):
        methods = []
        for method in plan["formal_methods"]:
            unit = FORMAL / question / str(seed) / method
            if unit not in failures and not (unit / "validated.json").exists():
                methods.append(method)
        return tuple(methods)
    for methods, questions in itertools.groupby(plan["cases"], key=remaining):
        if methods:
            return list(questions), methods
    return None


def main():
    os.chdir(ROOT)
    with (ROOT / "run/gdn.gpu.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        protocol = BASE / "endpoint_protocol.json"
        assert digest(protocol) == digest(ROOT / "run/gdn/endpoint_protocol.json") == PROTOCOL
        assert load(BASE / "qualification/qualified.json")["backend_id"] == BACKEND
        plan = load(protocol)
        assert digest(ROOT / "run/gdn/fit/masks_frozen.json") == plan["frozen_masks"]
        (OUT / "failures").mkdir(exist_ok=True)
        failures = set()
        for receipt in sorted((OUT / "failures").glob("*.json")):
            saved = load(receipt)
            record_failure(FORMAL / saved["unit"], ROOT / saved["log"], saved["observed_returncode"], failures)
        for method, logfile in (("H_row_c_16", OLD / "original_panel.log"),
                                ("H_row_c_random11939", OUT / "prior_continuation.log")):
            unit = FORMAL / "aime26_10/1" / method
            if unit not in failures:
                record_failure(unit, logfile, None, failures)
        for seed in plan["historical_seeds"]:
            while True:
                batch = next_batch(plan, seed, failures)
                if batch is None:
                    break
                questions, methods = batch
                units = [FORMAL / question / str(seed) / method for question in questions for method in methods]
                for unit in units:
                    if (unit / "start.json").exists() and not (unit / "result.json").exists():
                        raise RuntimeError("An earlier unfinished request needs inspection: " + str(unit))
                args = ["bash", "gdn_sglang.sh", "formal", "--seeds", str(seed), "--questions",
                        *(str(int(q.rsplit("_", 1)[1])) for q in questions), "--methods", *methods]
                tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
                log = OUT / ("worker_" + tag + ".log")
                print(tag, args, flush=True)
                with log.open("xb") as output:
                    result = subprocess.run(args, stdout=output, stderr=subprocess.STDOUT, pass_fds=(lock.fileno(),))
                if result.returncode == 0:
                    assert all((unit / "validated.json").exists() for unit in units)
                    continue
                label, _ = invalid_logits(log)
                candidates = [unit for unit in units if unit.name == label and (unit / "start.json").is_file()
                              and not (unit / "validated.json").exists()]
                if len(candidates) != 1:
                    raise RuntimeError("Ambiguous failed request in " + str(log))
                record_failure(candidates[0], log, result.returncode, failures)

        subprocess.run(["bash", "run.sh", "gdn", "score", "--sglang"], check=True)
        subprocess.run(["bash", "gdn_sglang.sh", "readouts"], check=True, pass_fds=(lock.fileno(),))
        cpu = dict(os.environ, CUDA_VISIBLE_DEVICES="")
        subprocess.run(["/srv/recurrent-assets/.conda/envs/ling-sglang-aime26/bin/python", "-B", "gdn_sglang_summary.py"],
                       check=True, env=cpu)
        valid = sum(1 for _ in FORMAL.glob("*/*/*/validated.json"))
        expected = len(plan["cases"]) * len(plan["historical_seeds"]) * len(plan["formal_methods"])
        assert valid + len(failures) == expected
        print("Original panel attempted:", valid, "validated,", len(failures), "numeric failures out of", expected, flush=True)


if __name__ == "__main__":
    main()
