"""Read and validate the closed point receipts used by the SGLang runner."""
from hashlib import sha256
import json
import re


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def disposition(folder, batch, steps, expected_groups):
    exit_path = folder / "exit.code"
    code = exit_path.read_text().strip() if exit_path.is_file() else None
    if code == "0":
        manifest = read(folder / "manifest.json")
        rows = [read(folder / f"m{j}.json") for j in range(expected_groups)]
        assert len(manifest["groups"]) == len(rows) == expected_groups
        for row in rows:
            assert row["graph"] == row["steps"] == steps and row["batch"] == batch
            assert row["batch_hist"] == {str(batch):steps} and len(row["slots"]) == batch
        total = sum(row["total"] for row in rows)
        elapsed = sum(row["elapsed"] for row in rows)
        return dict(status="ok", total=total, elapsed=elapsed, tok_s=total / elapsed,
                    graph_steps=steps * len(rows), peak_reserved_bytes=max(r["peak_reserved"] for r in rows),
                    peak_allocated_bytes=max(r["peak_allocated"] for r in rows),
                    source_manifest_sha256=sha256((folder / "manifest.json").read_bytes()).hexdigest(),
                    refresh_count=0, accepted=None, proposed=None)
    output = folder / "worker.log"
    if not output.is_file():
        return dict(status="failed", stage="preflight", owner_exit=code)
    log = output.read_text(errors="replace")
    if "CLOCK_START" in log:
        stage = "decode"
    elif "BEGIN 0 requests=" in log:
        stage = "prefill_or_admission"
    elif "Capture target" in log:
        stage = "graph_capture"
    elif "KV Cache is allocated" in log:
        stage = "warmup"
    else:
        stage = "model_or_runtime_init"
    status = "failed"
    if re.search(r"CUDA out of memory|torch\.OutOfMemoryError|CUDA_ERROR_OUT_OF_MEMORY", log, re.I):
        status = "oom"
    elif re.search(r"Full-batch KV capacity rejected|Not enough (?:memory|GPU memory)|exceeds available|insufficient (?:device|GPU) memory", log, re.I):
        status = "capacity_rejected"
    elif re.search(r"OutOfResources|too many resources requested for launch", log, re.I):
        status = "kernel_resource_failed"
    return dict(status=status, stage=stage, owner_exit=code, tail="\n".join(log.splitlines()[-18:])[-4096:])
