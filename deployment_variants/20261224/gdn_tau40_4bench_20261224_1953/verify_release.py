"""Validate this publication without the private models, tokens, host or GPUs."""
import difflib
import hashlib
import os
from pathlib import Path
import subprocess
import sys

if not __debug__:
    raise RuntimeError("Assertions are required")
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
code = Path(__file__).resolve().parent
repo = code.parents[2]
data = repo / "results" / code.name
runner = code / "TAU40_4Bench"
sys.path.insert(0, str(runner))
from bridge import render
from plan import BASE, digest, rd, verify


def check_manifest(path):
    for line in path.read_text().splitlines():
        value, name = line.split(None, 1)
        assert digest(path.parent / name) == value, name


def main():
    for f in (runner / "CHECKSUMS.sha256", data / "RELEASE.sha256",
              data / "tables/CHECKSUMS.sha256", code / "CHECKSUMS.sha256",
              data / "CHECKSUMS.sha256"):
        check_manifest(f)
    # Only hashes of the two private instruction documents are distributed.
    originals = dict(line.split(None, 1)[::-1] for line in
                     (code / "original_package.sha256").read_text().splitlines())
    sources = verify(repo)
    for name, (path, h) in rd(runner / "sources.json").items():
        assert originals.pop("upstream/" + path) == h
        assert hashlib.sha256(sources[name]).hexdigest() == h
    for line in (runner / "CHECKSUMS.sha256").read_text().splitlines():
        h, name = line.split(None, 1)
        assert originals.pop(name) == h
    assert set(originals) == {"README.md", "TAU40_4Bench_Codex.md"}
    for name in ("jobs.csv", "panel.csv", "sources.json"):
        assert digest(runner / name) == digest(data / name)
    for scope in ("short", "speed"):
        queue = rd(data / scope / "queue.json")
        assert queue["base"] == BASE
        assert queue["package"] == digest(code / "original_package.sha256")
        scripts = render(sources, scope)
        hashes = {k: hashlib.sha256(v).hexdigest() for k, v in scripts.items()
                  if k.startswith("code/")}
        assert hashes == rd(data / scope / "checks/runner.json")
        patch = []
        for target, blob in scripts.items():
            original = sources["short/" + Path(target).name]
            patch.extend(difflib.unified_diff(
                original.decode().splitlines(True), blob.decode().splitlines(True),
                fromfile="a/" + target, tofile="b/" + target))
        assert "".join(patch) == (code / (scope + ".patch")).read_text()
        obs = rd(data / scope / "instrumentation.json")
        assert len(obs) == 16
        for name, engine in obs.items():
            assert engine["ring"] == 32 and engine["checkpoint"] == "torch.float32"
            assert engine["kv_dtype"] == "torch.bfloat16" and engine["p0"] == "aligned2"
            if "SD" in name:
                assert engine["mtp_matches"] and engine["action_parity"]
                assert engine["target_split_count"] == engine["draft_extend_split_count"] == 32
                assert engine["target_widths"] == engine["draft_extend_widths"] == list(range(2, 17))
                if "qual" in name:
                    assert engine["tie"] == [0, 1, 0] and engine["comparisons"] == 8280
                    assert engine["eager_graph"] and engine["switches"] == 480
    env = os.environ.copy()
    env.pop("PREVIOUS", None)
    subprocess.run([sys.executable, "-B", str(runner / "selftest.py"), str(repo)],
                   check=True, env=env)
    subprocess.run([sys.executable, "-B", str(data / "recount.py")], check=True)
    print("PASS: 4160 new requests, 50 rates, 80 effects, 48 aggregates, 600 depths")


if __name__ == "__main__":
    main()
