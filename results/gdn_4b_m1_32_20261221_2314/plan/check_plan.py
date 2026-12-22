"""Validate the original 32-row input and the order of the 224 benchmark requests. No GPU needed."""
from collections import Counter
from pathlib import Path
import argparse
import csv
import hashlib

ROOT = Path(__file__).resolve().parent
CSV = ROOT / "GDN_4B_32_manifest.csv"
JOBS = ROOT / "jobs_224.csv"
SHA = "5e9bf3b44ffed37152b6ecb1ac1ffafb2ce4aa4c42637a536263b2c9d5621839"
GROUPS = {
    ("low", "8K"):   ((4, 5, 6, 7), 5, 0),
    ("low", "32K"):  ((3, 4, 5, 6), 5, 1),
    ("high", "8K"):  ((2, 3, 4, 5), 2, 2),
    ("high", "32K"): ((1, 2, 3, 4), 1, 4),
}
COLUMNS = ("first_fixed_k", "candidate_k_a", "candidate_k_b", "candidate_k_c")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def plan():
    assert hashlib.sha256(CSV.read_bytes()).hexdigest() == SHA, "Check the original manifest bytes"
    inputs = read_csv(CSV)
    assert len(inputs) == len({r['key'] for r in inputs}) == len({r['input_sha256'] for r in inputs}) == 32
    assert {(r['entropy'], r['context'], int(r['gpu']), int(r['fold'])) for r in inputs} == {
        (*group, gpu, fold) for group in GROUPS for gpu in range(2) for fold in range(4)
    }
    jobs = []
    for gpu in range(2):
        rows = sorted([r for r in inputs if int(r["gpu"]) == gpu], key=lambda r: int(r["order_on_card"]))
        assert [int(r["order_on_card"]) for r in rows] == list(range(1, 17))
        counts = Counter()
        at = 0
        for block in ("ar", "spec"):
            for r in rows:
                ks, first, offset = GROUPS[r["entropy"], r["context"]]
                assert sorted(int(r[key]) for key in COLUMNS) == list(ks) and int(r['first_fixed_k']) == first
                assert int(r["max_new_tokens"]) == 4096
                assert int(r["input_tokens"]) + 4096 + 16 <= 40750
                names = ["linear11", "svip-tuned"] + ["fixed" + str(k) for k in ks]
                shift = (int(r["fold"]) + offset + 3 * gpu) % 6
                seq = [(i + shift) % 6 for i in (0, 1, 5, 2, 4, 3)] if block=="spec" else [None]
                for slot, i in enumerate(seq, 1):
                    at += 1
                    method = "ar" if i is None else names[i]
                    if i is not None:
                        counts[i, slot] += 1
                    jobs.append(dict(gpu=gpu, card_sequence=at, block=block,
                        order_on_card=r["order_on_card"], key=r["key"], entropy=r["entropy"],
                        context=r["context"], fold=r["fold"], method=method,
                        max_new_tokens=4096, input_sha256=r["input_sha256"]))
        assert at == 112
        assert len(counts) == 36 and min(counts.values()) == 2 and max(counts.values()) == 3
    assert len(jobs) == len({(r["key"],r["method"]) for r in jobs}) == 224
    assert all(sum(r['method']==m for r in jobs)==32 for m in ('ar','linear11','svip-tuned'))
    return jobs


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run Python without -O for validation")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--generate", action="store_true", help="Create jobs_224.csv only if it does not exist")
    args = p.parse_args()
    expected = plan()
    if args.generate and not JOBS.exists():
        with JOBS.open("x", encoding="utf-8-sig", newline="") as stream:
            w = csv.DictWriter(stream, fieldnames=list(expected[0]))
            w.writeheader()
            w.writerows(expected)
    assert read_csv(JOBS) == [{k: str(v) for k,v in r.items()} for r in expected], "Schedule mismatch"
    print("OK: 32 prompts, 224 unique jobs, 112 per GPU, 32 AR + 32 M1 + 32 SVIP + 128 native fixed.")
    print("Largest input plus 4096 output and 16 verification positions:", max(int(r["input_tokens"]) for r in read_csv(CSV)) + 4112)
