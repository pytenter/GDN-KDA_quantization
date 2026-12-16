"""Recalculate published Utility-v3 replay rates and paired ratios with the stdlib."""
import csv
import gzip
import hashlib
import json
import math
import re
import subprocess
from collections import defaultdict
from pathlib import Path

SOURCE = Path(__file__).resolve().parent
ROOT = SOURCE.parents[2]
DATA = ROOT / "results/gdn_mtp_v3_component_ablation_20261216"


def require(test, message):
    if not test:
        raise ValueError(message)


def rows(name):
    reader = gzip.open if name.endswith(".gz") else open
    with reader(DATA / name, "rt", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sources():
    manifest = json.loads((DATA / "manifest.json").read_text())
    for name, sha in manifest["code"].items():
        path = SOURCE / name
        require(digest(path) == sha, f"Original source mismatch in {name}")
        if path.suffix == ".py":
            compile(path.read_bytes(), name, "exec")
        if path.suffix == ".sh":
            subprocess.run(["bash", "-n", str(path)], check=True)
    seen = set()
    for line in (DATA / "SHA256SUMS").read_text().splitlines():
        sha, name = line.split("  ", 1)
        path = (ROOT / name).resolve()
        require(path.is_relative_to(DATA) or path.is_relative_to(SOURCE), name)
        require(name not in seen and digest(path) == sha, name)
        seen.add(name)
    require(len(seen) > len(manifest["code"]), "Missing release manifest")
    for field, value in json.loads((DATA / "audit.json").read_text()).items():
        require(manifest[field] == value, field)
    require(manifest["new_gpu_runs"] == 0, "Unexpected online run")
    print(f"{len(seen)} release files verified. Original sources: {len(manifest['code'])}.")


def replay():
    expected = {}
    for name in ("04_factorial.csv", "10_transfer.csv", "11_candidates.csv"):
        for r in rows(name):
            key = (r["phase"] + "_" + r["method"], r["group"])
            if key in expected:
                require(expected[key]["tok_s"] == r["tok_s"], str(key))
            expected[key] = r
    methods = ["P3_refit_A" + s for s in ("00", "01", "10", "11")]
    methods += ["P9_A_U3", "P9_B_U3", "P10_A", "P10_B", "P10_C"]
    identities = None
    for method in methods:
        by_group = defaultdict(list)
        keys = set()
        for r in rows(method + ".csv.gz"):
            key = (r["group"], r["prompt_id"], r["prefix"], r["fold"])
            require(key not in keys and re.fullmatch("[0-9a-f]{64}", r["prefix"]), str(key))
            keys.add(key)
            require(0 <= int(r["actual_accepted"]) <= int(r["k"]) <= 15, str(key))
            require(float(r["n"]) == int(r["actual_accepted"]) + 1, str(key))
            require(0 < float(r["time_s"]) < math.inf, str(key))
            by_group[r["group"]].append(r)
        if identities is None:
            identities = keys
        require(len(keys) == 2852 and keys == identities, method)
        for group, count in (("speed8", 1382), ("speed32", 1470)):
            item = expected[method, group]
            subset = by_group[group]
            require(len(subset) == count == int(item["prefixes"]), method)
            require(len({r["prompt_id"] for r in subset}) == 64 == int(item["prompts"]), group)
            total = math.fsum(float(r["n"]) for r in subset)
            seconds = math.fsum(float(r["time_s"]) for r in subset)
            for field, value in (("total_n", total), ("total_s", seconds), ("tok_s", total / seconds)):
                require(abs(float(item[field]) - value) <= 0.000501, f"{method} {group} {field}")
            print(f"{method:14} {group:7} {total:5.0f} tokens / {seconds:9.6f} s = {total / seconds:.3f} tok/s")


def paired():
    grouped = defaultdict(dict)
    for r in rows("paired_prompts.csv"):
        pair = (r["group"], r["A"], r["B"])
        require(r["id"] not in grouped[pair], str(pair))
        grouped[pair][r["id"]] = r
    count = 0
    for r in rows("paired.csv"):
        if r["unit"] == "tok/s":  # Interaction contrasts have a different estimand.
            continue
        pair = (r["group"], r["A"], r["B"])
        prompts = grouped.pop(pair)
        require(len(prompts) == int(r["prompts"]) == 64, str(pair))
        n, t, n0, t0 = (math.fsum(float(x[c]) for x in prompts.values())
                        for c in ("n", "t", "n0", "t0"))
        require(math.isclose((n / t) / (n0 / t0), float(r["ratio"]), rel_tol=1e-9), str(pair))
        count += 1
    require(not grouped and count == 150, "Incomplete paired comparison")
    print(f"{count} prompt-paired aggregate ratios verified.")


if __name__ == "__main__":
    sources()
    replay()
    paired()
