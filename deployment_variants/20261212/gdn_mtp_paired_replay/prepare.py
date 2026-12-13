"""Freeze paired replay positions from the verified k=3 repeat-zero trace."""

from argparse import ArgumentParser
from array import array
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path


DATASETS = ("speed8", "speed32")
FRACTIONS = (0.08, 0.20, 0.30, 0.43, 0.56, 0.69, 0.80, 0.92)
DEPTHS = (3, 4, 5, 6, 7)
CAP = 4096


def read(path):
    return json.loads(path.read_text())


def file_hash(path):
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def ids_hash(ids):
    values = array("I", ids)
    return sha256(values.tobytes()).hexdigest()


def freeze(prior):
    run = prior / "results/timing-k3"
    assert (prior / "ops/timing-k3.exit").read_text().strip() == "0"
    assert read(prior / "ops/final-verification.json")["passed"]
    manifest = read(run / "manifest.json")
    assert (manifest["k"], manifest["verify_width"], manifest["circular_slots"]) == (3, 4, 16)
    sources = {row["rid"]: row for row in read(run / "requests.json")
               if row["mode"] == "timing" and row["repeat"] == 0}
    rounds = defaultdict(list)
    with (run / "rounds.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            rid, = row["ids"]
            if row["mode"] == "DECODE" and rid in sources:
                start = row["before"][rid]
                final = min(row["after"][rid], sources[rid]["output_tokens"])
                if start < final:
                    rounds[rid].append((start, final))
    prompts = []
    for d in DATASETS:
        fixture = prior / "inputs" / f"{d}.json"
        assert file_hash(fixture) == manifest["freeze_sha"][d]
        data = read(fixture)
        assert data["revision"] == manifest["prompt_revision"] and len(data["cases"]) == 16
        for index, case in enumerate(data["cases"]):
            row = sources[f"replay-long-timing-{d}-0-{index}"]
            ids = case["input_ids"]
            ref = row["output_ids"]
            count = row["output_tokens"]
            assert row["input_id"] == case["id"] and ids_hash(ids) == row["input_sha256"]
            assert count == len(ref) and ids_hash(ref) == row["output_sha256"]
            assert rounds[row["rid"]][-1][1] == count
            assert all(p[1] == q[0] for p, q in zip(rounds[row["rid"]], rounds[row["rid"]][1:]))
            interior = [a for a, _ in rounds[row["rid"]] if a >= 4 and count - a >= 16]
            points = []
            taken = set()
            for q in FRACTIONS:
                position = min((p for p in interior if p not in taken),
                               key=lambda p: (abs(p - (interior[0] + q * (interior[-1] - interior[0]))), p))
                taken.add(position)
                region = "early" if q < 1/3 else ("middle" if q < 2/3 else "late")
                points.append((position, region))
            edges = [a for a, _ in rounds[row["rid"]] if 1 <= count - a < 16]
            edge = min(edges, key=lambda p: (abs(count - p - 4), p))
            stop = row["finish"]["type"]
            points.append((edge, "edge_eos" if stop == "stop" else "edge_cap"))
            prompts.append(dict(
                key=f"paired-{d}-{index}", group=d, index=index, prompt_id=case["id"],
                prompt_tokens=len(ids), input_sha256=row["input_sha256"],
                archived_id=row["rid"], archived_output_tokens=count,
                archived_output_sha256=row["output_sha256"], archived_finish=stop,
                samples=[dict(
                    position=position, region=region, distance_to_archived_stop=count-position,
                    prefix_sha256=ids_hash(ids+ref[:position]), anchor=ref[position-1],
                    cap_remaining=CAP-position,
                ) for position,region in sorted(points)],
            ))
    return dict(
        data_revision=manifest["prompt_revision"], input_files=manifest["freeze_sha"],
        canonical="archived k=3 repeat 0, natural continuous decode",
        archived_requests_sha256=file_hash(run/"requests.json"),
        archived_rounds_sha256=file_hash(run/"rounds.jsonl"),
        draft_depths=DEPTHS, fixed_reference_depth=7, ring_slots=16, repeats=3,
        stratification=dict(interior_fractions=FRACTIONS, edge_target_remaining=4),
        archived_manifest=manifest, prompts=prompts,
    )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("prior", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plan = freeze(args.prior)
    with args.output.open("x") as stream:
        json.dump(plan, stream, indent=2)
        stream.write("\n")
    print(f"Froze {len(plan['prompts'])} prompts and {sum(len(p['samples']) for p in plan['prompts'])} positions.")
