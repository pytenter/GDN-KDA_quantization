"""Check that the native branch retained the captured history and proposals."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from runner import key, rows


def read(path):
    return json.loads(path.read_bytes())


def compare(run, strategy):
    import torch

    results = {}
    for mode in ("fp", "lq"):
        baseline = run / f"{strategy}-{mode}-capture"
        branch = run / f"{strategy}-{mode}-branch"
        cached, actual = (torch.load(p / "hidden.pt", map_location="cpu", weights_only=True)
                          for p in (baseline, branch))
        assert cached.keys() == actual.keys()
        assert all(torch.equal(cached[k].view(torch.int16), actual[k].view(torch.int16))
                   for k in cached)
        sampled = dict((key(r), (r["target_position"], r["target_token"], r["next_token"]))
                       for r in rows(baseline / "proposer-inputs.jsonl"))
        restored = dict((key(r), (r["position"], r["target_token"], r["next_token"]))
                        for r in rows(branch / "proposer-inputs.jsonl"))
        assert sampled == restored and len(sampled) == len(cached)
        previous, native = ({key(r): r for r in rows(p / "acceptance.jsonl")} for p in (baseline, branch))
        assert previous.keys() == native.keys()
        for k, row in native.items():
            for field in ("prefix_sha256", "accepted", "proposed", "target_top1"):
                assert previous[k][field] == row[field], (strategy, mode, k, field)
        proof = read(branch / "capture-proof.json")["transactions"]
        assert proof["counts"]["swap"] == len(native)
        assert proof["last_transaction"]["actual_write_maps_verified"]
        assert proof["last_transaction"]["restore_exact"]
        positions = None
        if strategy == "F":
            original, replayed = (read(p / "selection.json") for p in (baseline, branch))
            observed, restored = ({(r["request_id"], r["generated_prefix"]): r
                                   for r in data["records"] if r["branch"] == "native"
                                   and "generated_prefix" in r}
                                  for data in (original, replayed))
            assert observed.keys() == restored.keys() == cached.keys(), (
                mode, len(observed), len(restored), len(cached))
            for k in cached:
                assert observed[k] == restored[k], (mode, k)
            positions = dict(native_position_hashes_and_refresh_equal=True, prefixes=len(cached))
        results[mode] = dict(prefixes=len(cached), native_hidden_bitwise_equal=True,
                             native_token_position_equal=True, verification_equal=True,
                             exact_restore=proof, selection=positions,
                             native_tape_sha256=sha256((baseline/"acceptance.jsonl").read_bytes()).hexdigest())
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("strategy", choices=("B", "F"))
    args = p.parse_args()
    data = compare(args.run, args.strategy)
    with (args.run/f"{args.strategy}-isolation.json").open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
