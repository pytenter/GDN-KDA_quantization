"""Qualify matching causal transactions and reduce the paired timing windows."""

from argparse import ArgumentParser
from collections import defaultdict
import csv
import json
from math import fsum
from pathlib import Path
from statistics import median

from runner import write


def read(path):
    return json.loads(path.read_text())


def first_difference(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b, strict=True), 1) if x != y), None)


def qualify(output):
    import torch

    states = torch.load(output / "qualification.pt", weights_only=True, map_location="cpu")
    requests = {r["rid"]: r for r in read(output / "requests.json") if r["phase"] == "qual"}
    graph = read(output / "draft-graphs.json")
    shapes = graph["capture_shapes"]
    a = [{k: v for k, v in s.items() if k != "route"} for s in shapes if s["route"] == "extend"]
    b = [{k: v for k, v in s.items() if k != "route"} for s in shapes if s["route"] == "grouped"]
    assert a and a == b and len(a) == 1 and a[0]["rows"] == 4
    receipt = {}
    for point in sorted({r["point"] for r in requests.values()}):
        pair = [next(r for r in requests.values() if r["point"] == point and r["route"] == route)
                for route in ("extend", "grouped")]
        left, right = (states[r["rid"]] for r in pair)
        fork = first_difference(*(r["output_ids"] for r in pair))
        results = []
        for old, new in zip(left, right):
            keys = ("position", "before", "candidates", "submitted", "accept_length",
                    "ring_before", "ring_after", "draft_kv")
            unequal = {key: [old[key], new[key]] for key in keys if old[key] != new[key]}
            row = dict(round=old["round"], position=old["position"], accepted=old["accepted_drafts"],
                       forced_column=old["forced_column"], ring_fold=bool(old["ring_before"][2]), unequal=unequal,
                       target_top1_equal=old["target"]["top1"] == new["target"]["top1"],
                       draft_selected_top1_equal=old["draft"]["top1"][old["accept_length"] - 1] ==
                       new["draft"]["top1"][new["accept_length"] - 1])
            if old["snapshot"] and new["snapshot"]:
                baseline, optimized = (x["draft_logits"].double() for x in (old, new))
                delta = (optimized - baseline)
                row.update(
                    target_logits_exact=torch.equal(old["target_logits"], new["target_logits"]),
                    draft_logits_relative_l2=float(delta.norm() / baseline.norm().clamp_min(1e-12)),
                    draft_logits_max_abs=float(delta.abs().max()),
                    target_committed_state_exact=old["valid_state_sha"] == new["valid_state_sha"],
                )
            results.append(row)
        passed = (fork is None and len(left) == len(right) and all(
            not r["unequal"] and r["target_top1_equal"] and r["draft_selected_top1_equal"] and
            r.get("target_logits_exact", True) and r.get("target_committed_state_exact", True) and
            r.get("draft_logits_relative_l2", 0) < .01 for r in results
        ) and len({r["accepted"] for r in results}) >= 2 and any(r["ring_fold"] for r in results))
        receipt[point] = dict(passed=passed, first_output_fork=fork, rounds=[len(left), len(right)],
                              accept_lengths=sorted({1 + r["accepted"] for r in results}), comparison=results)
    write(output / "qualification.json", dict(capture_shapes=shapes, points=receipt))
    assert all(x["passed"] for x in receipt.values()), "see qualification.json"


def summarize(output, repeats):
    requests = [r for r in read(output / "requests.json") if r["phase"] == "timing"]
    assert len(requests) == repeats * 4
    graph = read(output / "draft-graphs.json")
    diagnostic = {(r["rid"], r["iteration"]): r for r in read(output / "draft-events.json")}
    events = defaultdict(set)
    for rid, i in diagnostic:
        events[rid].add(i)
    rounds = defaultdict(list)
    for line in (output / "rounds.jsonl").read_text().splitlines():
        frame = json.loads(line)
        rid, = frame["ids"]
        rounds[rid].append(frame)
    results = []
    per_round = []
    for req in requests:
        rid = req["rid"]
        guard = {i + d for i in events[rid] for d in range(-3, 4)}
        wall_rows, profile_rows = [], []
        for prev, r in zip(rounds[rid], rounds[rid][1:]):
            if r["mode"] != "DECODE" or prev["mode"] != "DECODE":
                continue
            i = r["forward_iter"]
            before, after = r["before"][rid], r["after"][rid]
            if before < 16 or after - before != r["accepted_drafts"][0] + 1:
                continue
            assert i in graph["replay_iterations"][rid] and r["verify_graph"] and r["target_query_rows"] == 4
            assert all(g["graph_requests"] == g["real_requests"] == 1 for g in r["graph"].values())
            row = dict(rid=rid, iteration=i, before=before, tokens=after - before,
                       context=req["prompt_tokens"] + before + 3, wall_ms=(r["done_ns"] - prev["done_ns"]) / 1e6)
            if (rid, i) in diagnostic:
                profile_rows.append({**row, **diagnostic[rid, i], "scope": "profile"})
            elif i not in guard and prev["forward_iter"] not in guard:
                wall_rows.append({**row, "scope": "wall"})
        assert len(wall_rows) >= 25 and len(profile_rows) >= 10, (rid, len(wall_rows), len(profile_rows))
        per_round.extend(wall_rows + profile_rows)
        tokens = sum(r["tokens"] for r in wall_rows)
        wall_ms = fsum(r["wall_ms"] for r in wall_rows)
        results.append(dict(
            rid=rid, point=req["point"], route=req["route"], repeat=req["repeat"], input_sha256=req["input_sha256"],
            output_sha256=req["output_sha256"], rounds=len(wall_rows), timed_tokens=tokens,
            tokens_per_round=tokens / len(wall_rows), wall_ms_per_round=wall_ms / len(wall_rows),
            decode_tps=1000 * tokens / wall_ms, profile_rounds=len(profile_rows),
            draft_extend_gpu_ms=fsum(r["draft_extend_gpu_ms"] for r in profile_rows) / len(profile_rows),
            extend_graph_gpu_ms=fsum(r["extend_graph_gpu_ms"] for r in profile_rows) / len(profile_rows),
            actual_context_min=min(r["context"] for r in wall_rows),
            actual_context_max=max(r["context"] for r in wall_rows),
        ))
    grouped = {}
    for point in sorted({r["point"] for r in requests}):
        by_key = {(r["repeat"], r["route"]): r for r in results if r["point"] == point}
        samples = {(r["repeat"], r["route"]): r for r in requests if r["point"] == point}
        pair_rows = []
        for i in range(repeats):
            a, b = by_key[i, "extend"], by_key[i, "grouped"]
            assert a["input_sha256"] == b["input_sha256"]
            fork = first_difference(*(samples[i, r]["output_ids"] for r in ("extend", "grouped")))
            pair_rows.append(dict(repeat=i, first_output_fork=fork, extend=a, grouped=b,
                                  tps_ratio=b["decode_tps"] / a["decode_tps"],
                                  draft_extend_saved_ms=a["draft_extend_gpu_ms"] - b["draft_extend_gpu_ms"],
                                  wall_saved_ms=a["wall_ms_per_round"] - b["wall_ms_per_round"]))
        grouped[point] = dict(pairs=pair_rows, same_output_pairs=sum(p["first_output_fork"] is None for p in pair_rows),
                              median_tps_ratio=median(p["tps_ratio"] for p in pair_rows),
                              median_saved_gpu_ms=median(p["draft_extend_saved_ms"] for p in pair_rows))
    write(output / "summary.json", grouped)
    with (output / "timing.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    with (output / "timed-rounds.jsonl").open("w") as stream:
        for item in per_round:
            stream.write(json.dumps(item, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    args = p.parse_args()
    qualify(args.directory)
    count = read(args.directory / "manifest.json")["repeats"]
    summarize(args.directory, count)
