"""Reproduce paired AUROC/Brier differences without rewriting the archived CSV."""
import csv
import math
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.reader(f))


def main():
    if not __debug__:
        raise SystemExit("Use Python without -O")
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "paired.csv"
        subprocess.run([sys.executable, "-B", str(HERE / "extra_auc.py"),
                        str(HERE / "TAU40_P1_Results"), str(path)], check=True)
        generated = read_csv(path)
    archive = read_csv(HERE / "auroc_diff.csv")
    assert archive[0] == generated[0] and len(archive) == 5
    for a, b in zip(archive[1:], generated[1:], strict=True):
        assert a[:5] == b[:5] and len(a) == len(b) == len(archive[0])
        for name, x, y in zip(archive[0][5:], a[5:], b[5:], strict=True):
            assert math.isclose(float(x), float(y), rel_tol=0, abs_tol=1e-12), (a[:2], name, x, y)
    print("PASS 4 paired AUROC and Brier contrasts with 95% intervals")


if __name__ == "__main__":
    main()
