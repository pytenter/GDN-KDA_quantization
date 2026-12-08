"""Run the two-model batch-64 matrix serially and validate each live receipt."""

import argparse
from hashlib import sha256
from itertools import product
import json
from math import isclose, isfinite
import os
from pathlib import Path
import re
import subprocess
import sys
import time


HERE = Path(__file__).resolve().parent
BASE = Path(os.environ.get("PRO6000_ASSETS", "/srv/pro6000-assets"))
UUID = "77ced253-a332-7481-b0a0-75d3237bf389"
BATCH = 64
STEPS = 64
MODELS = ("gdn", "kda")
LENGTHS = (4096, 8192)
ARMS = tuple(product("ABF", ("fp", "lq")))
ORDERS = (ARMS, ARMS[::-1], ARMS[3:] + ARMS[:3])
OOM = re.compile(r"OutOfMemoryError|CUDA out of memory|no available memory for the cache", re.I)


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def validate(path, log, key):
    model, length, strategy, precision, repeat = key
    manifest, timing = (read(path / file) for file in ("manifest.json", "timing.json"))
    assert read(path / "exit.json")["returncode"] == 0
    width = 1 if strategy == "A" else 4
    assert (manifest["model"], manifest["context"], manifest["strategy"], manifest["precision"],
            manifest["repeat"], manifest["batch"], manifest["steps"], manifest["width"],
            manifest["diagnostic"]) == (*key, BATCH, STEPS, width, False), "manifest identity"
    assert manifest["uuid"].lower().removeprefix("gpu-") == UUID, "device identity"
    cfg = manifest["config"]
    assert cfg["tensor_parallel_size"] == 1 and cfg["max_num_seqs"] == BATCH, "engine batch"
    assert cfg["dtype"] == "bfloat16" and cfg["kv_cache_dtype"] == "auto", "precision options"
    assert not cfg["enable_prefix_caching"] and cfg["max_model_len"] == length + 1024, "context or cache"
    assert cfg["compilation_config"] == dict(cudagraph_mode="FULL_DECODE_ONLY",
                                            cudagraph_capture_sizes=[BATCH * width]), "graph shape"
    assert ("speculative_config" in cfg) == (strategy != "A"), "decode strategy"
    if width == 4:
        assert cfg["speculative_config"]["method"] == "mtp"
        assert cfg["speculative_config"]["num_speculative_tokens"] == 3
    inputs = manifest["inputs"]
    assert len(inputs) == BATCH and all(item["tokens"] == length for item in inputs.values())
    # Archived source IDs can yield identical 4K/8K text prefixes. Disabled
    # prefix caching and the live scheduler rows verify independent requests.
    assert all(re.fullmatch(r"[a-f0-9]{64}", item["sha256"]) for item in inputs.values())
    assert timing["active_rows"] == [[BATCH, BATCH * width, STEPS]] and not timing["preemptions"], "full batch"
    graph_count = 4 if (model, strategy) == ("gdn", "F") else 1
    assert timing["graph_replays_per_round"] == [graph_count] * STEPS, "graph replays"
    emitted = timing["per_round"]
    assert len(emitted) == STEPS and all(BATCH <= count <= BATCH * width for count in emitted)
    assert set(timing["outputs"]) == set(inputs), "timed output identities"
    assert timing["committed"] == sum(emitted) == sum(v["count"] for v in timing["outputs"].values())
    assert isfinite(timing["seconds"]) and timing["seconds"] > 0
    assert isclose(timing["tok_s"], timing["committed"] / timing["seconds"], rel_tol=1e-12)
    state_path = path / ("precision_probe.json" if model == "gdn" else "state_path.json")
    assert state_path.stat().st_size > 0, "recurrent state execution receipt"
    if strategy != "A":
        if model == "gdn":
            target = read(path / "target_verifier.json")
            before, after = target["before"], target["after"]
            assert after["splits"] == 16 and after["verification_width"] == 4
            assert after["batch"] == BATCH and len(after["layers"]) == 8
            for layer, stat in after["layers"].items():
                assert stat["full_batch_rounds"] - before["layers"][layer]["full_batch_rounds"] == STEPS
                assert stat["last_query_widths"] == [4] * BATCH
        else:
            target = read(path / "target_mla_graph.json")
            before, after = target["before"], target["after"]
            assert after["rounds"] - before["rounds"] == STEPS and after["width"] == 4
            assert BATCH * width in after["query_shapes"]
            prefixes = after["first_request_prefixes"]
            assert prefixes == list(range(prefixes[0], prefixes[0] + width))
    if strategy == "F":
        before, after = timing["selection_before"], timing["selection_after"]
        assert after["budget"] == 2048 and after["refreshes"] > before["refreshes"]
        assert after["last_refresh"]["source"] == "target"
        assert after["dense_decode_reads"] == before["dense_decode_reads"]
    else:
        assert timing["selection_before"] is None and timing["selection_after"] is None
    lines = log.read_text(errors="replace").splitlines()
    start, = [index for index, line in enumerate(lines) if line == "CLOCK_START"]
    end, = [index for index, line in enumerate(lines) if line.startswith("DONE ")]
    assert start < end, "timing boundaries"
    assert not any("JIT compilation" in line or "Autotuning kernel" in line for line in lines[start + 1:end])


def key_for(row):
    return tuple(row[k] for k in ("model", "context", "strategy", "precision", "repeat"))


def qualify(row, root):
    path, log = (root / row[field] for field in ("receipt", "log"))
    try:
        validate(path, log, key_for(row))
    except (AssertionError, IndexError, KeyError, OSError, ValueError) as e:
        row.update(status="receipt_failed", detail=repr(e))
    else:
        row.pop("detail", None)
        row.update(status="accepted", manifest_sha256=sha(path / "manifest.json"),
                   timing_sha256=sha(path / "timing.json"))


def append_receipt(journal, row):
    with journal.open("a") as stream:
        stream.write(json.dumps(row, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def run_case(root, key, base):
    model, length, strategy, precision, repeat = key
    label = f"{model}-{length}-b{BATCH}-{precision}-{strategy}-r{repeat}"
    parent = root / "cases" / label
    parent.mkdir(parents=True, exist_ok=True)
    receipt = parent / str(time.time_ns())
    log = receipt.with_suffix(".log")
    module = HERE / f"{model}_case.py"
    argv = [sys.executable, "-B", "-u", str(module), "--length", str(length),
            "--precision", precision, "--strategy", strategy, "--repeat", str(repeat),
            "--out", str(receipt), "--base", str(base)]
    print("START", label, flush=True)
    with log.open("x") as stream:
        result = subprocess.run(argv, stdout=stream, stderr=subprocess.STDOUT, check=False)
    receipt.mkdir(exist_ok=True)
    (receipt / "exit.json").write_text(json.dumps(dict(returncode=result.returncode, argv=argv)) + "\n")
    row = dict(model=model, context=length, strategy=strategy, precision=precision, repeat=repeat,
               batch=BATCH, receipt=str(receipt.relative_to(root)), log=str(log.relative_to(root)),
               returncode=result.returncode, runner_sha256=sha(module))
    if result.returncode == 0:
        qualify(row, root)
    else:
        lines = log.read_text(errors="replace").splitlines()
        errors = [line for line in lines if OOM.search(line)]
        row.update(status="oom" if errors else "failed", detail="\n".join((errors or lines)[-8:]))
    print(row["status"].upper(), label, row.get("detail", ""), flush=True)
    return row


def plan(models, lengths, repeats):
    for repeat in repeats:
        for length, model in product(lengths, models):
            for strategy, precision in ORDERS[repeat - 1]:
                yield model, length, strategy, precision, repeat


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--model", choices=MODELS, nargs="+", default=MODELS)
    parser.add_argument("--length", choices=LENGTHS, type=int, nargs="+", default=LENGTHS)
    parser.add_argument("--repeat", choices=(1, 2, 3), type=int, nargs="+", default=(1, 2, 3))
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    jobs = list(plan(args.model, args.length, args.repeat))
    if args.plan:
        for key in jobs:
            print(*key)
        return
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=True)
    journal = root / "index.jsonl"
    outcomes = {}
    if journal.is_file():
        for line in journal.read_text().splitlines():
            row = json.loads(line)
            outcomes[key_for(row)] = row
    for key in jobs:
        existing = outcomes.get(key)
        if existing and existing["status"] == "receipt_failed" and existing["returncode"] == 0:
            refreshed = existing.copy()
            qualify(refreshed, root)
            if refreshed["status"] == "accepted":
                refreshed["qualification_reused_raw_run"] = True
                append_receipt(journal, refreshed)
                existing = refreshed
                outcomes[key] = existing
        if existing and existing["status"] == "accepted":
            path = root / existing["receipt"]
            assert sha(path / "manifest.json") == existing["manifest_sha256"]
            assert sha(path / "timing.json") == existing["timing_sha256"]
            validate(path, root / existing["log"], key)
            print("RESUME", *key, flush=True)
            continue
        if existing and not args.retry_failed:
            print("RECORDED", *key, existing["status"], flush=True)
            continue
        row = run_case(root, key, args.base)
        append_receipt(journal, row)
        outcomes[key] = row


if __name__ == "__main__":
    main()
