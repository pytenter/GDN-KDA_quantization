"""Run capacity probes and the three paired benchmarks serially on one GPU."""

from argparse import ArgumentParser
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from runner import write

ARMS = ("A", "B-Snapshot", "B-Replay")


def utc():
    return datetime.now(timezone.utc).isoformat()


def error_tail(log):
    lines = log.read_text(errors="replace").splitlines()
    relevant = [x.strip() for x in lines if any(s in x.lower() for s in
                ("out of memory", "runtimeerror", "valueerror", "assertionerror",
                 "unsupported", "no space", "not enough", "cuda error", "nv_gpuctrperm"))]
    return (relevant or lines)[-5:]


class Run:
    def __init__(self, root):
        self.root = root
        self.results = root/"results"
        self.source = root/"source"
        self.journal = root/"driver.jsonl"

    def record(self, event):
        with self.journal.open("a") as stream:
            stream.write(json.dumps(dict(utc=utc(), **event), allow_nan=False) + "\n")
        print(json.dumps(dict(utc=utc(), **event)), flush=True)

    def ready(self):
        command = ["nvidia-smi", "-i", os.environ["MOTIVATION_GPU"], "--query-compute-apps=pid",
                   "--format=csv,noheader,nounits"]
        for _ in range(8):
            pids = subprocess.check_output(command, text=True, timeout=10).strip()
            if not pids:
                return
            time.sleep(1)
        raise RuntimeError(f"GPU has active compute processes: {pids}")

    def one(self, label, config, phase, *args):
        target = self.results/label
        if (target/"complete.json").is_file():
            self.record(dict(label=label, result="verified prior attempt reused"))
            return True
        if target.exists():
            saved = target.with_name(target.name + f".incomplete-{time.time_ns()}")
            target.rename(saved)
        self.ready()
        log = self.root/"logs"/(label + ".log")
        if log.exists():
            log.rename(log.with_name(log.name + f".{time.time_ns()}"))
        command = ["bash", str(self.source/"run.sh"), config, phase, str(target), *map(str,args)]
        started = time.monotonic()
        with log.open("w") as stream:
            child = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, env=os.environ)
            self.record(dict(label=label, result="started", pid=child.pid, argv=command))
            code = child.wait()
        ok = code == 0 and (target/"complete.json").is_file()
        result = dict(label=label, result="completed" if ok else "failed", returncode=code,
                      seconds=time.monotonic()-started, log=str(log))
        if not ok:
            result["errors"] = error_tail(log)
        self.record(result)
        return ok

    def common_batch(self):
        path = self.results/"common-batch.json"
        if path.is_file():
            return json.loads(path.read_bytes())["maximum"]
        trial_rows = []

        def probe(batch):
            results = {}
            for arm in ("B-Snapshot","B-Replay","A"):
                label = f"capacity-b{batch}-{arm}"
                prior_log = self.root/"logs"/(label+".log")
                pool_limit = (prior_log.is_file() and "Loaded weights leave no GPU memory for the KV cache"
                              in prior_log.read_text(errors="replace"))
                if pool_limit:
                    self.record(dict(label=label, result="prior KV pool limit revalidated", log=str(prior_log)))
                ok = not pool_limit and self.one(label, arm, "capacity", "--batch", batch)
                results[arm] = dict(success=ok, attempt=label)
                if not ok:
                    break
            trial_rows.append(dict(batch=batch, arms=results, common=all(
                results.get(arm,{}).get("success",False) for arm in ARMS)))
            write(self.results/"batch-search.json", trial_rows)
            return trial_rows[-1]["common"]

        lower, upper = 0, 1
        while upper <= 256 and probe(upper):
            lower, upper = upper, 2*upper
        assert lower > 0, "No common FP32 batch completed"
        while upper <= 256 and upper-lower > 1:
            point = (lower+upper)//2
            if probe(point):
                lower = point
            else:
                upper = point
        write(path, dict(maximum=lower, first_larger_failed=upper if upper<=256 else None,
                         probes=trial_rows, cap=256, require_sustained_full_real_batch=True,
                         source="SGLang cost includes prefill, GPU graphs, and native state allocations"))
        return lower

    def gsm(self, batch):
        if batch > 1:
            self.record(dict(label=f"formal-max-b{batch}", result="matrix started"))
        for repeat in range(3):
            for arm in ARMS[repeat:]+ARMS[:repeat]:
                self.one(f"gsm-b{batch}-r{repeat+1}-{arm}", arm, "gsm", "--batch", batch)
        for arm in ARMS[1:]:
            self.one(f"gsm-diagnostic-b{batch}-{arm}", arm, "diagnostic",
                     "--batch", batch, "--limit", max(batch,4))

    def layer(self):
        trace = self.results/"layer-gsm8k-trace"
        if not self.one(trace.name, "B-Snapshot", "trace", "--limit", 1, "--eager"):
            return
        self.ready()
        env = dict(os.environ, PYTHONPATH=str(self.root/"runtime/python"),
                   CUDA_VISIBLE_DEVICES=os.environ["MOTIVATION_GPU"])
        cmd = [sys.executable, "-B", str(self.source/"layer_bench.py"), str(trace), str(self.results/"layer.json")]
        with (self.root/"logs"/"layer.log").open("w") as log:
            status = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env).returncode
        self.record(dict(label="layer", result="completed" if status == 0 else "failed", returncode=status))
        if status:
            return
        for arm in ("Snapshot","Replay"):
            self.ready()
            log_path = self.root/"logs"/f"dram-{arm}.log"
            with log_path.open("w") as log:
                ncu = subprocess.run(["ncu", "--target-processes", "all", "--profile-from-start", "off",
                                      "--metrics", "dram__bytes_read.sum,dram__bytes_write.sum",
                                      "--csv", "--log-file", str(self.results/f"dram-{arm}.csv"),
                                      *cmd, "--profile", arm], stdout=log, stderr=subprocess.STDOUT,
                                     env=env, check=False)
            self.record(dict(label=f"dram-{arm}", result="profiler exited", returncode=ncu.returncode,
                             log=str(log_path), errors=error_tail(log_path) if ncu.returncode else []))

    def speed(self):
        for dataset in ("speed8","speed32"):
            window = self.results/f"window-v3-{dataset}"
            self.one(window.name, "C-Replay", "smoke", "--input", dataset, "--limit", 1, "--cap", 128)
            witness = window/"window_reads.jsonl"
            paths = {json.loads(line)["path"] for line in witness.read_text().splitlines()} if witness.is_file() else set()
            if not (window/"complete.json").is_file() or paths != {"draft_decode_1","draft_decode_2","draft_append"}:
                self.record(dict(label=f"{dataset}-C-Replay", result="blocked", reason="actual window reads not qualified"))
                candidates = ("B-Replay",)
            else:
                candidates = ("B-Replay","C-Replay")
            for block in range(2):
                for arm in (candidates if block==0 else candidates[::-1]):
                    self.one(f"{dataset}-{arm}-block{block+1}", arm, "speed",
                             "--input", dataset, "--offset", block*8, "--limit", 8)
            for arm in candidates:
                self.one(f"{dataset}-diagnostic-{arm}", arm, "diagnostic", "--input", dataset, "--limit", 4)


def main():
    parser = ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    root = args.root
    with (root/"driver.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        fixed = json.loads((root/"results/qualification.json").read_bytes())
        assert fixed["passed"] and fixed["shared_rounds"] and fixed["merges"]
        mode = Run(root)
        batch = mode.common_batch()
        if batch > 1:
            mode.gsm(batch)
        mode.layer()
        mode.speed()
        mode.gsm(1)
        mode.record(dict(label="matrix", result="attempted every applicable point"))


if __name__ == "__main__":
    main()
