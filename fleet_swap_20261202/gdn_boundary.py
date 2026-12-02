"""Finish the interrupted GDN question on its original GPU using its admitted worker."""
import fcntl
import importlib.util
import os
import subprocess
import time
from pathlib import Path

from gdn_return import atomic
from prepare import B, GPROTO, LG0, read, sha, write


def module(name, source):
    spec = importlib.util.spec_from_file_location(name, source)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def finish_question():
    os.chdir(B)
    original = module("original_gdn_switch", B / "gdn_cuda_graph/switch.py")
    continuation = module("original_gdn_continuation", original.OLD / "continue_formal.py")
    evidence = B / "run/fleet_swap_20261202/gdn-boundary"
    evidence.mkdir(parents=True, exist_ok=True)
    physics = B / "run/gdn.gpu.lock"
    question = "aime26_30"
    plan = read(original.BASE / "endpoint_protocol.json")
    assert sha(original.BASE / "endpoint_protocol.json") == continuation.PROTOCOL == GPROTO
    assert plan["frozen_masks"] == sha(B / "run/gdn/fit/masks_frozen.json")
    gate = read(original.STATUS / "qualified.json")
    assert gate["admission"] == sha(original.QUAL / "qualified.json")
    assert gate["smoke"] == sha(original.QUAL / "smoke.json")
    runtime = read(original.QUAL / "runtime.json")
    assert runtime["gpu"] == "GPU-" + LG0
    continuation.BACKEND = read(original.QUAL / "qualified.json")["backend_id"]
    assert continuation.BACKEND == runtime["backend_id"]
    units = [original.FORMAL / q / "1" / label for q in plan["cases"] for label in plan["formal_methods"]]
    required = max(len(case["ids"]) + case["cap"] for case in plan["cases"].values())

    def preserve_exit():
        current = read(original.STATUS / "worker.json")
        owned = read(original.STATUS / "formal_exit.json")
        assert all(current[key] == owned[key] for key in ("pid", "ticks", "log"))
        log = Path(owned["log"])
        assert current["action"] == "formal" and current["args"][:5] == ["--seeds", "1", "--questions", "30", "--methods"]
        info = dict(owned, log_sha256=sha(log), args=current["args"])
        write(evidence / (log.stem + ".exit.json"), info)
        return current, owned, log

    with (original.STATUS / "manager.lock").open("a+") as manager, physics.open("a+") as gpu:
        fcntl.flock(manager, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(gpu, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            current, owned, log = preserve_exit()
            failed = set(original.failures())
            if owned["returncode"]:
                trace = log.read_text(errors="replace")
                weight_oom = "OutOfMemoryError" in trace and "create_weights(" in trace and "load_model" in trace
                kv_oom = "Loaded weights leave no GPU memory for the KV cache" in trace and "_profile_available_bytes" in trace
                capacity = original.preclaim_capacity(log, required)
                if weight_oom or kv_oom or capacity:
                    attempted = [original.FORMAL / question / "1" / label for label in current["args"][5:]]
                    assert not any((unit / "start.json").exists() for unit in attempted)
                    # Original BF16 language-model parameters and the output head alone occupy 17078 MiB.
                    # SGLang decides whether the full requested context fits at each admission.
                    retry_after = max(0, log.stat().st_mtime + 300 - time.time())
                    while True:
                        free = int(subprocess.check_output(["nvidia-smi", "--id=GPU-" + LG0,
                                   "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True))
                        atomic(evidence / "state.json", dict(state="waiting_for_capacity", free_mib=free,
                               prior_exit=owned["returncode"], log=log.name, utc=original.utc()))
                        if free >= 17078 and retry_after <= 0:
                            break
                        time.sleep(12)
                        retry_after = max(0, log.stat().st_mtime + 300 - time.time())
                else:
                    label, _ = continuation.invalid_logits(log)
                    assert label in current["args"][5:]
                    unit = original.FORMAL / question / "1" / label
                    continuation.record_failure(unit, log, owned["returncode"], failed)
            pending = continuation.next_batch(plan, 1, failed)
            if pending is None:
                complete, recorded = original.verify_units(units)
                assert complete + len(recorded) == len(units)
                write(evidence / "finished.json", dict(scored=complete, retained=len(recorded),
                      last_log_sha256=sha(log), gpu=runtime["gpu"], protocol=GPROTO))
                return
            questions, methods = pending
            assert questions == [question] and all(m in plan["formal_methods"] for m in methods)
            assert not any((original.FORMAL / question / "1" / m / "start.json").exists() for m in methods)
            atomic(evidence / "state.json", dict(state="running_original_worker", question=question, seed=1,
                   methods=methods, utc=original.utc()))
            original.worker("formal", ["--seeds", "1", "--questions", "30", "--methods", *methods], gpu)
