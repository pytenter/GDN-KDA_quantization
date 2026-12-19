#!/usr/bin/env bash
# Reassemble the public experiment tree, verify the upstream seal, then recompute in isolation.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
data="$here/../../../results/$(basename "$here")"
export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1
export PYTHON=$("${PYTHON:-python3}" -c 'import sys; print(sys.executable)')
work=$(mktemp -d "${TMPDIR:-/tmp}/kda-p26-p27.XXXXXXXX")
echo "Working directory  $work"
"$PYTHON" -B - "$here" "$data" "$work" <<'PY'
from pathlib import Path
import hashlib, shutil, sys
code, results, dst = map(Path, sys.argv[1:])
for folder in (code, results):
    for line in (folder / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        rel = Path(name)
        if rel.is_absolute() or ".." in rel.parts:
            raise ValueError(name)
        if hashlib.sha256((folder / rel).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Invalid checksum for {folder.name}/{name}")
for line in (code / "archive.sha256").read_text().splitlines():
    _, name = line.split("  ", 1)
    rel = Path(name)
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError(name)
    src = code / rel
    if rel.parts[0] == "results":
        src = results / rel.relative_to("results")
    elif name == "README.md":
        src = code / "REPRODUCE.md"
    (dst / rel).parent.mkdir(exist_ok=True, parents=True)
    shutil.copyfile(src, dst / rel)
shutil.copyfile(code / "archive.sha256", dst / "SHA256SUMS")
PY
"$PYTHON" -B "$work/src/seal.py" check "$work"
bash "$work/recompute.sh"
"$PYTHON" -B - "$data" "$work" <<'PY'
import csv, math, sys
from pathlib import Path
reference, work = map(Path, sys.argv[1:])
tolerated = {"T2_paired.csv": {"lo", "hi"}, "T4_natural.csv": {"repeat4"}}
n = drift = 0
for line in (work / "SHA256SUMS").read_text().splitlines():
    _, name = line.split("  ", 1)
    if not name.startswith("results/"):
        continue
    n += 1
    expected = reference / Path(name).name
    actual = work / name
    if expected.read_bytes() == actual.read_bytes():
        continue
    if expected.name not in tolerated:
        raise ValueError(f"Result changed in {name}")
    with expected.open(newline="") as a, actual.open(newline="") as b:
        left, right = csv.DictReader(a), csv.DictReader(b)
        if left.fieldnames != right.fieldnames:
            raise ValueError(name)
        for i, (x, y) in enumerate(zip(left, right, strict=True), 2):
            for col in x:
                if x[col] == y[col]:
                    continue
                if col not in tolerated[expected.name] or not math.isclose(
                    float(x[col]), float(y[col]), rel_tol=0, abs_tol=1e-14
                ):
                    raise ValueError(f"Unexpected difference in {name} row {i} field {col}")
                drift += 1
print(f"Verified {n} result files, {drift} floating-point differences within tolerance")
PY
