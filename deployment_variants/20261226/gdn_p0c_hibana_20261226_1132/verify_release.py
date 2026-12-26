"""Check the local P0-C release against the original manifests and rerun statistics."""
import collections
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
CODE = HERE / "code"
RES = HERE.parents[2] / "results" / HERE.name
DATA = RES / "P0_local_results"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest(path):
    files = {}
    for line in path.read_text().splitlines():
        digest, name = line.split("  ", 1)
        assert not Path(name).is_absolute() and ".." not in Path(name).parts
        assert name not in files
        files[name] = digest
    return files


def check(directory):
    files = manifest(directory / "CHECKSUMS.sha256")
    for name, digest in files.items():
        assert sha(directory / name) == digest, name
    return files


def main():
    if not __debug__ or sys.version_info[:2] != (3, 11):
        raise SystemExit("Use CPython 3.11 without -O for the frozen summation order.")
    check(HERE)
    check(RES)
    sources = check(CODE)
    check(DATA)
    meta = json.loads((DATA / "run.json").read_bytes())
    original = HERE / "ORIGINAL.sha256"
    assert sha(original) == meta["package"]
    expected = manifest(original)
    assert set(expected) - set(sources) == {"README.md", "GDN_P0_Codex.md"}
    assert all(expected[name] == value for name, value in sources.items())
    for name in ("design.py", "recompute.py", *(n for n in sources if n.startswith("data/"))):
        assert sha(DATA / name) == sources[name], name
    assert meta["site"] == "local" and meta["bootstrap"] == 50000
    with (DATA / "requests.csv").open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == len({x["job_id"] for x in rows}) == meta["timings"] == 4916
    assert collections.Counter(x["stage"] for x in rows) == dict(
        qual=120, hqual=60, dev=256, short=3840, long=640)
    pairs = collections.defaultdict(list)
    for x in rows:
        assert x["gpu"] == "0"
        if x["stage"] in ("short", "long"):
            pairs[x["model"], x["dataset"], x["key"]].append(x)
    assert len(pairs) == 896
    for (model, task, _), group in pairs.items():
        k = meta["selection"][model]["fixed"][task]
        assert len(group) == 5
        assert {x["method"] for x in group} == {
            "ar", f"fixed{k}", "svip-tuned", "hibana", "linearTau11"}
        for field in ("input_sha256", "history_sha256", "output_sha256", "output_tokens", "stop"):
            assert len({x[field] for x in group}) == 1, field
        assert all(x["ids_equal"] == "1" for x in group)
    print("P0-C: verified 896 matched sets, 4480 measurements and 436 auxiliary requests.", flush=True)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    subprocess.run([sys.executable, "-B", "recompute.py"], cwd=DATA, env=env, check=True)


if __name__ == "__main__":
    main()
