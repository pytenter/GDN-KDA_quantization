"""Recompute model throughput and GPU memory from closed batch 128 receipts."""

import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import median


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", type=Path, required=True)
    parser.add_argument("--capacity", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    source, out = args.bench, args.out
    index = source / "index.jsonl"
    rows = {(r["model"], r["context"], r["strategy"], r["precision"], r["repeat"]): r
            for r in map(json.loads, index.read_text().splitlines())}
    assert len(rows) == 72
    assert (source/"logs/retry-import.exit").read_text().strip() == "0"
    layer_rows = read(out/"3a/summary.json")
    layer_kernel = read(out/"3a/manifest.json")["author_kernels_sha256"]
    assert len(layer_rows)==8
    for r in layer_rows:
        assert r["cuda_graph_steps"]==64 and r["flushes_per_request"]==4 and len(r["pairs"])==5
        assert r["qualification"]["clock_after_each_step"]==list(range(1,16))+[0]
        assert max(r["qualification"]["readout_relative_l2"]) < .04
    by_group = defaultdict(list)
    for (model, length, strategy, precision, repeat), row in rows.items():
        assert row["status"] == "accepted"
        p = source / row["receipt"]
        assert digest(p/"manifest.json")==row["manifest_sha256"] and digest(p/"timing.json")==row["timing_sha256"]
        m, t, a = (read(p / f) for f in ("manifest.json","timing.json","capacity_admission.json"))
        assert read(p/"exit.json")["returncode"]==0 and m["author_source_sha256"]["kernels.py"]==layer_kernel
        width=1 if strategy=="A" else 4
        assert m["batch"]==128 and t["active_rows"]==[[128,width*128,64]] and not t["preemptions"]
        assert t["graph_replays_per_round"]==[4 if strategy=="F" else 1]*64
        assert m["config"]["kv_cache_memory_bytes"]==a.get("explicit_cache_bytes",a.get("explicit_kv_cache_memory_bytes"))
        assert not m["config"]["enable_prefix_caching"]
        assert m["config"]["mamba_ssm_cache_dtype"]=="float32"
        assert t["committed"]==sum(t["per_round"])
        by_group[model,length,strategy,precision].append(dict(
            repeat=repeat,tok_s=t["committed"]/t["seconds"],pool_bytes=a["physical_kv_pool_bytes"],
            peak_allocated_bytes=t["peak_allocated_bytes"],peak_reserved_bytes=t["peak_reserved_bytes"],
            free_after_capture_bytes=a["memory"]["free_bytes"]))
    metrics = []
    for (model,length,strategy,precision), data in sorted(by_group.items()):
        assert len(data)==3
        metrics.append(dict(model=model,context=length,batch=128,strategy=strategy,precision=precision,
                       n=len(data),peak_allocated_gib=median(d["peak_allocated_bytes"] for d in data)/2**30,
                       peak_reserved_gib=median(d["peak_reserved_bytes"] for d in data)/2**30,
                       physical_pool_gib=median(d["pool_bytes"] for d in data)/2**30,
                       free_after_capture_gib=median(d["free_after_capture_bytes"] for d in data)/2**30,
                       median_tok_s=median(d["tok_s"] for d in data)))
    with (out/"3bc-batch128.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)
    cap = read(args.capacity/"gdn/summary.json")
    kda_log = args.capacity/"kda/index.jsonl"
    kda = [r for r in map(json.loads,kda_log.read_text().splitlines()) if r["phase"]=="formal"]
    layers = {name: next(r["layout"] for r in layer_rows if r["model"]==name)
              for name in ("gdn","kda")}
    result = dict(valid_batch128_repeats=72,matched_layer_author_kernels_sha256=layer_kernel,
         batch128_source_index_sha256=digest(index),metric_rows=metrics,physical_layer_layouts=layers,
         prefix_caching=False,recurrent_storage="INT8 views inside reserved FP32-sized recurrent slots",
         gdn_8k_capacity=dict(max_common_tested=cap["max_common_batch"],next_result=cap["upper_failure"][0]["status"]),
         kda_8k_capacity=dict(common_verified_lower_bound=128,
                              higher_formal_attempts=[dict(batch=r["batch"],status=r["status"],returncode=r["returncode"])
                                                      for r in kda]))
    (out/"3bc-summary.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print("Verified all 72 model receipts and matching 3A author kernel SHA.")


if __name__=="__main__":
    main()
