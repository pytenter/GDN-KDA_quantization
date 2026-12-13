"""Join uninstrumented scheduler windows to separate Nsight profiling ranges."""

from argparse import ArgumentParser
from array import array
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from math import fsum
from pathlib import Path
import sqlite3

from analyze import duration_union, target_nodes
from runner import write


POINTS = (10240, 40960, 81920)
WIDTH = 2048


def read(path):
    return json.loads(path.read_text())


def category(name):
    if "_verify_mla_prefix_stage1" in name or "BatchPrefillWithPagedKVCache" in name:
        return "attention_scan"
    if "_verify_mla_combine_stage2" in name or "MergeStates" in name:
        return "attention_merge"
    if name == "_fwd_kernel":
        return "attention_scan"
    if "gdn_replayssm_exact_fold_kernel" in name or "gdn_replayssm_spec_circular_kernel" in name:
        return "gdn_flush"
    return "verify_other"


def draft_attention(path, draft_route="extend"):
    with sqlite3.connect(path) as db:
        verify = list(db.execute(
            "SELECT text,start,end,globalTid FROM NVTX_EVENTS "
            "WHERE text LIKE 'GDN_STUDY_VERIFY_%' AND end IS NOT NULL ORDER BY start"
        ))
        threads = {tid for _, _, _, tid in verify}
        assert len(threads) == 1
        launches = list(db.execute(
            "SELECT r.start,r.correlationId FROM CUPTI_ACTIVITY_KIND_RUNTIME r "
            "JOIN StringIds s ON s.id=r.nameId WHERE r.globalTid=? "
            "AND s.value LIKE 'cudaGraphLaunch%' ORDER BY r.start", (threads.pop(),)
        ))
        assert len(launches) == 3 * len(verify)
        # The three GPU graphs of each round are draft, verify and post-accept
        # draft extend. Check the middle graph against its actual NVTX range.
        tagged = {}
        for index, (text, start, stop, _) in enumerate(verify):
            iteration = int(text.rsplit("_", 1)[1])
            draft, target, extend = launches[3 * index:3 * index + 3]
            assert draft[0] < start <= target[0] <= stop < extend[0]
            tagged[draft[1]] = iteration, "draft_propose_attention"
            tagged[extend[1]] = iteration, "draft_extend_attention"
        rows = defaultdict(list)
        for corr, name, start, end, gx, gy, gz in db.execute(
            "SELECT k.correlationId,s.value,k.start,k.end,k.gridX,k.gridY,k.gridZ FROM CUPTI_ACTIVITY_KIND_KERNEL k "
            "JOIN StringIds s ON s.id=k.shortName WHERE k.graphNodeId>0 AND s.value IN "
            "('_fwd_grouped_kernel_stage1','_fwd_kernel_stage2','_fwd_kernel',"
            "'_verify_mla_prefix_stage1','_verify_mla_combine_stage2')"
        ):
            if corr in tagged:
                rows[corr].append((name, start, end, (gx, gy, gz)))
        extend_counts = {
            "extend": Counter(_fwd_kernel=1),
            "grouped": Counter(_verify_mla_prefix_stage1=1, _verify_mla_combine_stage2=1),
        }
        expected = {
            "draft_propose_attention": Counter(_fwd_grouped_kernel_stage1=2, _fwd_kernel_stage2=2),
            "draft_extend_attention": extend_counts[draft_route],
        }
        elapsed = defaultdict(dict)
        for corr, (iteration, stage) in tagged.items():
            kernels = rows[corr]
            assert Counter(name for name, _, _, _ in kernels) == expected[stage]
            if stage == "draft_extend_attention" and draft_route == "grouped":
                assert {name: grid for name, _, _, grid in kernels} == {
                    "_verify_mla_prefix_stage1": (1, 4, 32),
                    "_verify_mla_combine_stage2": (1, 16, 1),
                }
            elapsed[iteration][stage] = duration_union([(a, b) for _, a, b, _ in kernels]) / 1e6
        return elapsed


def profile_round(step, nodes, draft_nodes, path):
    assert step["shape"] == [1, 1, 4]
    assert step["history_kv"] == step["seq_lens"]
    intervals = defaultdict(list)
    grids = defaultdict(set)
    counts = Counter()
    visited = set()
    for pi in nodes:
        identity = (pi["correlation"], pi["node"])
        assert identity not in visited
        visited.add(identity)
        name = pi["name"]
        counts[name] += 1
        kind = category(name)
        intervals[kind].append((pi["start"], pi["end"]))
        grids[kind].add(tuple(pi["grid"]))
    assert sum(counts.values()) == len(nodes) and intervals["attention_scan"]
    assert len([n for n in nodes if "gdn_replayssm_exact_fold_kernel" in n["name"]]) == 24
    assert len([n for n in nodes if "gdn_replayssm_spec_circular_kernel" in n["name"]]) == 48
    assert len(intervals["attention_scan"]) == 8
    assert len(intervals["attention_merge"]) in (0, 8)
    if path.startswith("grouped"):
        assert len(intervals["attention_merge"]) == 8
        splits = int(path.rsplit("-", 1)[-1])
        assert all(x == 1 and z == splits for x, _, z in grids["attention_scan"])
    categories = ("attention_scan", "attention_merge", "gdn_flush", "verify_other")
    gpu = {k: duration_union(intervals[k]) / 1e6 for k in categories}
    sum_types = fsum(gpu.values())
    verify_union = duration_union([i for name in categories for i in intervals[name]]) / 1e6
    stamps = step["gpu_intervals_ms"]
    elapsed = step["gpu_ms"]
    order = ("draft", "verify_forward", "accept", "state_commit", "draft_extend")
    stage_spans = [stamps[name] for name in order]
    # Events are recorded on the same stream. Leave any overlap visible rather
    # than equating the sum of individual kernels to the round wall clock.
    serial_overlap = max(0.0, fsum(b - a for a, b in stage_spans) - duration_union(stage_spans))
    gpu.update(
        draft=elapsed["draft"] + elapsed["draft_extend"],
        draft_propose=elapsed["draft"], draft_extend=elapsed["draft_extend"],
        verify=elapsed["verify_forward"], accept=elapsed["accept"], commit=elapsed["state_commit"],
        accept_commit=elapsed["accept"] + elapsed["state_commit"],
        attention=duration_union(intervals["attention_scan"] + intervals["attention_merge"]) / 1e6,
        graph_and_timer_residual=elapsed["verify_forward"] - verify_union,
        verify_kernel_union=verify_union, verify_kernel_overlap=sum_types - verify_union,
        outer_event_overlap=serial_overlap,
    )
    for phase in ("draft_propose", "draft_extend"):
        stage = f"{phase}_attention"
        assert 0 < draft_nodes[stage] <= gpu[phase] + .001
        gpu[stage] = draft_nodes[stage]
    return dict(**step, grouped_gpu_ms=gpu, kernel_counts=counts,
                scan_grids=sorted(grids["attention_scan"]),
                merge_grids=sorted(grids["attention_merge"]),
                streams=sorted({n["stream"] for n in nodes}))


def summarize(root, route, draft_route="extend"):
    p = root / "results/winner"
    assert (root / "ops/winner.exit").read_text().strip() == "0"
    audit = read(p / "complete.json")
    assert audit["passed"] and audit["output_tokens"] == 81920
    request, = read(p / "requests.json")
    assert request["output_tokens"] == 81920 and request["cached_tokens"] == request["retractions"] == 0
    assert sha256(array("I", request["output_ids"]).tobytes()).hexdigest() == request["output_sha256"]
    config = read(p / "split-protocol.json")
    if route.startswith("grouped"):
        assert config["split_count"] == int(route.rsplit("-", 1)[-1])
    assert config["target_history"] == config["draft_history"] == "full"
    physical = read(p / "physical.json")["physical"]
    assert physical["buffers"]["temporal"]["dtype"] == "torch.float32" and physical["periodic_replay"]
    assert physical["ring_length"] == 16 and physical["state_kv_dtype"] == "torch.bfloat16"
    if draft_route == "grouped":
        proof = read(p / "draft-extend-path.json")
        assert proof["route"] == "grouped" and proof["history"] == "full" and proof["splits"] == 32
        assert proof["split_partial"] == proof["merge"] == "float32" and proof["persistent_kv"] == "bfloat16"
        assert proof["actual_graph_replays_including_warmup"] >= audit["full_decode_rounds"]
    profile = read(p / "profile-intervals.json")
    nodes = {}
    draft_nodes = {}
    sources = sorted((root / "results").glob("winner-nodes.*.sqlite"))
    assert len(sources) == 3, sources
    for source in sources:
        current = target_nodes(source)
        assert not nodes.keys() & current.keys()
        nodes.update(current)
        wave = draft_attention(source, draft_route)
        assert wave.keys() == current.keys()
        draft_nodes.update(wave)
    observations = {}
    for record in profile["records"]:
        iteration = record["iteration"]
        assert iteration in nodes, iteration
        observations[iteration] = profile_round(record, nodes[iteration], draft_nodes[iteration], route)
    assert set(nodes) == set(observations)
    dirty = set()
    for iteration in [*observations, *(item["iteration"] for item in profile["switches"])]:
        guard = profile["guard_rounds"]
        dirty.update(range(iteration - guard, iteration + guard + 1))
    rows = [json.loads(s) for s in (p / "rounds.jsonl").read_text().splitlines()]
    output = []
    prof_raw = []
    wall_raw = []
    for pnt in POINTS:
        prof, wall = [], []
        terminal_rounds_excluded = 0
        for prev, row in zip(rows, rows[1:]):
            if row["mode"] != "DECODE":
                continue
            rid, = row["ids"]
            low, high = row["before"][rid], row["after"][rid]
            if not pnt - WIDTH <= low < high <= pnt:
                continue
            if high - low != row["accepted_drafts"][0] + 1:
                assert high == audit["output_tokens"], row
                terminal_rounds_excluded += 1
                continue
            assert row["target_query_rows"] == row["verify_positions_per_request"] == 4
            assert row["verify_graph"] and row["graph"]["verify"]["real_requests"] == row["graph"]["verify"]["graph_requests"] == 1
            assert prev["mode"] == "DECODE" and row["done_ns"] > prev["done_ns"]
            iteration = row["forward_iter"]
            item = dict(iteration=iteration, point=pnt, before=low, after=high, tokens=high - low,
                        context=178 + low + 3, wall_ms=(row["done_ns"] - prev["done_ns"]) / 1e6)
            if iteration in observations:
                frame = observations[iteration]
                assert frame["point"] == pnt and frame["seq_lens"] == 178 + low - 1
                prof.append({**frame, **item})
            elif iteration not in dirty and prev["forward_iter"] not in dirty:
                wall.append(item)
        assert len(prof) >= 25 and wall
        assert not {r["iteration"] for r in prof} & {r["iteration"] for r in wall}
        wall_sum = fsum(r["wall_ms"] for r in wall)
        count = sum(r["tokens"] for r in wall)
        p_count = sum(r["tokens"] for r in prof)
        summed = {key: fsum(item["grouped_gpu_ms"][key] for item in prof)
                  for key in prof[0]["grouped_gpu_ms"]}
        output.append(dict(
            point=pnt, timed_rounds=len(wall), profile_rounds=len(prof),
            timed_tokens=count, profile_tokens=p_count, wall_ms_per_round=wall_sum / len(wall),
            profile_wall_ms_per_round=fsum(r["wall_ms"] for r in prof) / len(prof),
            terminal_rounds_excluded=terminal_rounds_excluded,
            tok_s=count * 1000 / wall_sum, wall_ms_per_token=wall_sum / count,
            submitted_per_round=count / len(wall), profile_submitted_per_round=p_count / len(prof),
            timed_output_bounds=[wall[0]["before"], wall[-1]["after"]],
            profiled_output_bounds=[prof[0]["before"], prof[-1]["after"]],
            actual_end_context=[min(r["context"] for r in wall), max(r["context"] for r in wall)],
            profiled_context=[min(r["context"] for r in prof), max(r["context"] for r in prof)],
            gpu_ms_per_round={key: val / len(prof) for key, val in summed.items()},
            gpu_ms_per_token={key: val / p_count for key, val in summed.items()},
        ))
        prof_raw.extend(prof)
        wall_raw.extend(wall)
    assert {r["iteration"] for r in prof_raw} == set(observations)
    for name, data in (("clean-rounds.jsonl", wall_raw), ("profile-rounds.jsonl", prof_raw)):
        with (root / name).open("w") as fd:
            for row in data:
                fd.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
    ref = read(root / "results/capture/requests.json")[0]["output_ids"]
    fork = next((i for i, (a, b) in enumerate(zip(ref, request["output_ids"], strict=True), 1) if a != b), None)
    summary = dict(route=route, windows=output, output_tokens=81920, output_sha256=request["output_sha256"],
                   capture_vs_winner_first_token_fork=fork, first_eos=read(p / "stream.json")["first_eos"],
                   nsight=[x.name for x in sources], separated_profiling_rounds=True)
    if draft_route == "grouped":
        summary["draft_extend_graph"] = proof
    write(root / "long-summary.json", summary)
    with (root / "long-timing.csv").open("w", newline="") as stream:
        flat = [{**{k: v for k, v in row.items() if not isinstance(v, dict)}, **{
            f"{part}_{key}": value for part, table in row.items() if isinstance(table, dict)
            for key, value in table.items()}} for row in output]
        writer = csv.DictWriter(stream, fieldnames=flat[0].keys())
        writer.writeheader()
        writer.writerows(flat)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("route")
    parser.add_argument("--draft-route", choices=("extend", "grouped"), default="extend")
    args = parser.parse_args()
    summarize(args.root, args.route, args.draft_route)
