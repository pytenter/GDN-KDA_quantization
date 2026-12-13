"""Search capacity on one bound GPU, then profile the selected batch and batch 1."""

from argparse import ArgumentParser
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time


def utc():
    return datetime.now(timezone.utc).isoformat()


def write(path, record):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def read(path):
    return json.loads(path.read_text()) if path.is_file() else None


class Campaign:
    def __init__(self, root):
        self.root = root
        self.gpu = os.environ["MOTIVATION_GPU"]
        self.probes = {}

    def event(self, **fields):
        record = dict(time=utc(), **fields)
        with (self.root / "driver.jsonl").open("a") as stream:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
        print(json.dumps(record, ensure_ascii=False), flush=True)

    def wait_idle(self):
        for _ in range(15):
            owned = subprocess.check_output([
                "nvidia-smi", "-i", self.gpu, "--query-compute-apps=pid", "--format=csv,noheader"
            ], text=True).strip()
            if not owned:
                return
            time.sleep(1)
        raise RuntimeError(f"GPU remained in use after the previous exit: {self.gpu}")

    def run(self, band, batch, profile=False):
        label = f"{band}k-b{batch}-{'profile' if profile else 'throughput'}"
        folder = self.root / "results" / label
        log = self.root / "logs" / (label + ".log")
        receipt = self.root / "logs" / (label + ".wait.json")
        initial_exit = self.root / "logs" / (label + ".exit")
        prior = read(receipt)
        if prior is None and initial_exit.is_file():
            returncode = int(initial_exit.read_text())
            write(receipt, dict(returncode=returncode, source="initial tmux Bash wait"))
        elif prior is not None:
            returncode = prior["returncode"]
        else:
            if folder.exists() or log.exists():
                raise RuntimeError(f"Run has artifacts without an exit receipt: {label}")
            self.wait_idle()
            cmd = ["bash", "source/run-long.sh", f"speed{band}", str(batch), str(folder)]
            if profile:
                cmd.append("--profile")
            self.event(event="launch", label=label, command=cmd)
            with log.open("x") as stream:
                returncode = subprocess.run(cmd, cwd=self.root, stdout=stream,
                                            stderr=subprocess.STDOUT, check=False).returncode
            write(receipt, dict(returncode=returncode, time=utc(), source="subprocess.wait"))
        complete = read(folder / "complete.json")
        hardware = read(folder / "physical.json") or {}
        declared = read(folder / "manifest.json") or {}
        if declared and (declared["gpu_uuid"] != self.gpu or declared["batch"] != batch
                         or declared["max_new_tokens"] != 8192 or declared["profile"] != profile
                         or declared["input"] != f"speed{band}"):
            raise RuntimeError(f"Existing run has an incompatible protocol: {label}")
        passed = returncode == 0 and complete is not None and complete["passed"]
        limit = (complete or {}).get("limit")
        log_text = log.read_text(errors="replace")
        if not passed and limit is None:
            if "KV cache pool is full. Retract requests." in log_text:
                limit = "kv_pool_retraction"
            elif "CUDA out of memory" in log_text or "torch.OutOfMemoryError" in log_text:
                limit = "cuda_oom_after_warmup" if "FORMAL_START" in log_text else "cuda_oom_during_startup_or_warmup"
            elif complete and complete["early_partial_decode_rounds"]:
                limit = "scheduler_split_before_requests_finished"
        proof = dict(label=label, band=band, batch=batch, passed=passed, returncode=returncode,
                     limit=limit, available_kv_tokens=hardware.get("available_kv_tokens"),
                     total_prompt_tokens=hardware.get("total_prompt_tokens"),
                     full_decode_rounds=(complete or {}).get("full_decode_rounds"),
                     log=str(log), result=str(folder))
        self.event(event="result", **proof)
        if not passed and (profile or limit is None):
            raise RuntimeError(f"Verify the failed run before continuing: {label}, see {log}")
        if not profile:
            self.probes[band, batch] = proof
            write(self.root / "capacity-probes.json", list(self.probes.values()))
        return proof

    def probe(self, band, batch):
        if (band, batch) not in self.probes:
            self.run(band, batch)
        return self.probes[band, batch]

    def measure_campaign(self):
        batch = 2
        if self.probe(32, batch)["passed"]:
            while self.probe(32, batch + 1)["passed"]:
                batch += 1
                if batch == 16:
                    raise RuntimeError("Frozen prompt list exhausted before finding the capacity limit")
        else:
            batch = 1
            if not self.probe(32, batch)["passed"]:
                raise RuntimeError("No sustained full batch fits the 32K input with the requested output")
        while not self.probe(8, batch)["passed"]:
            batch -= 1
            if not batch:
                raise RuntimeError("No common full 8192-token decode batch found")
            if not self.probe(32, batch)["passed"]:
                raise RuntimeError("Smaller 32K batch did not pass; inspect capacity receipts")
        selected = {str(band): self.probe(band, batch) for band in (32, 8)}
        next_batch = {str(band): self.probe(band, batch + 1) for band in (32, 8)}
        assert all(item["passed"] for item in selected.values())
        assert any(not item["passed"] for item in next_batch.values())
        write(self.root / "common-batch.json", dict(batch=batch, chosen=selected, next_batch=next_batch))
        for band in (32, 8):
            self.run(band, batch, profile=True)
        if batch > 1:
            for band in (32, 8):
                assert self.probe(band, 1)["passed"]
                self.run(band, 1, profile=True)
        write(self.root / "complete.json", dict(batch=batch, completed=utc()))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--lock", type=Path, required=True)
    args = parser.parse_args()
    with args.lock.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        Campaign(args.root.resolve()).measure_campaign()


if __name__ == "__main__":
    main()
