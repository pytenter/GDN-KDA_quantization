"""Recompute the paired 9B development snapshot. Never generate a freeze from it."""
from pathlib import Path
import collections
import hashlib
import json
import sys

HERE = Path(__file__).resolve().parent
SH = HERE.parents[2] / "results" / HERE.name / "sh"
sys.path.insert(0, str(SH / "P0_D_9B_D1"))
import recompute_d as rec


def main():
    if not __debug__:
        raise SystemExit("Assertions required.")
    rec.here = SH / "P0_D_9B_development"
    batches = rec.read("batches.csv.gz")
    requests = rec.read("requests.csv.gz")
    coverage = rec.read("coverage.csv")
    base = SH / "P0_D_9B_D1"
    panel = json.loads((base / "panel.json").read_bytes())["panel"]["dev"]
    protocol = (base / "protocol.json").read_bytes()
    profile = hashlib.sha256(protocol).hexdigest()
    assert len(panel) == 104 and len(batches) == 5622 and len(requests) == 10088
    assert {v["protocol_id"] for v in batches} == {profile}
    assert all(v["stage"] == "dev" and v["model"] == "9B" and v["rep"] == "0"
               for v in batches + requests)
    rec.check(batches, requests)
    for x in requests:
        item = panel[int(x["index"])]
        assert x["source"] == item["id"] and x["input_hash"] == item["input_sha256_uint32le"]
    frame = collections.defaultdict(list)
    for b in batches:
        frame[int(b["B"]), b["arm"]].append(b)
    expected = []
    for n in (1, 2, 3, 4, 8, 13):
        depths = range(1, 16) if n in (1, 3) else json.loads(protocol)["settings"]["candidate_depths"]
        expected += [(n, "A0")] + [(n, a + str(k)) for k in depths for a in "SR"]
    assert [(int(x["B"]), x["arm"]) for x in coverage] == expected
    assert len(coverage) == 130 and len(frame) == 97
    stats = []
    for x in coverage:
        n, a = int(x["B"]), x["arm"]
        assert (x["gpu0"] == x["gpu1"] == "sealed") == ((n, a) in frame) == (x["included"] == "1")
        if (n, a) not in frame:
            continue
        z = frame[n, a]
        assert rec.complete(z, "dev", n) and {v["gpu"] for v in z} == {"0", "1"}
        for r in z:
            assert set(json.loads(r["depth"])) == {a[1:]} and int(r["padding"]) == 0
        stats.append(dict(stage="dev", B=n, arm=a, **rec.summary(z)))
    raw = rec.rows(stats)
    dest = SH / "dev_rates.csv"
    if "--write" in sys.argv:
        dest.write_bytes(raw)
    else:
        assert dest.read_bytes() == raw
    print("9B dev snapshot PASS", len(stats), "cells,", len(batches), "batches,", len(requests), "requests")


if __name__ == "__main__":
    main()
