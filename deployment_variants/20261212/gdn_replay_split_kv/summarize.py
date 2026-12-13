"""Check fixed-prefix and rollback evidence and reduce paired 32K timings."""

from argparse import ArgumentParser
from collections import Counter
import csv
import json
from pathlib import Path
import statistics

from attention import LAYERS, SPLITS
from runner import write


def read(folder, name):
    return json.loads((folder / name).read_text())


def completed(root, name, route, *, diagnostic=False, batch=2):
    folder = root / "results" / name
    assert (root / "ops" / f"{name}.exit").read_text().strip() == "0", name
    assert read(folder, "complete.json")["passed"], name
    physical = read(folder, "physical.json")["physical"]
    path = read(folder, "target-path.json")
    protocol = read(folder, "split-protocol.json")
    assert physical["periodic_replay"] and not physical["snapshot"] and physical["ring_length"] == 16
    assert physical["buffers"]["temporal"]["dtype"] == "torch.float32"
    assert protocol["route"] == path["route"] == route
    assert protocol["target_history"] == protocol["draft_history"] == "full"
    assert path["split_count"] == (SPLITS if route == "grouped" else None)
    assert path["device_replay_counters_in_qualification"] == diagnostic
    assert {x["layer"] for x in path["dispatch_shapes"]
            if x["batch"] == batch and x["query_rows"] == 4 * batch} == set(LAYERS)
    assert all(x["query_dtype"] == x["kv_dtype"] == "torch.bfloat16" for x in path["dispatch_shapes"])
    return folder


def qualify(root):
    import torch
    from qualification import TRACE_ROUNDS

    baseline = completed(root, "extend-check", "extend", diagnostic=True)
    grouped = completed(root, "grouped-check", "grouped", diagnostic=True)
    poison = completed(root, "grouped-poison", "grouped", diagnostic=True)
    outcomes = []
    shared = []
    forked = False
    accepts = Counter()
    flushes = Counter()
    for index in range(TRACE_ROUNDS):
        old, new, changed = (
            torch.load(folder / "fixed-prefix" / f"{index:03d}.pt", weights_only=True)
            for folder in (baseline, grouped, poison)
        )
        for key in ("ids", "candidate_positions", "submitted",
                    "new_seq_lens", "shape", "attention_layer_replays"):
            assert new[key] == changed[key], (index, key)
        assert all([x["length"] for x in frame["prefix"]] == [p[0] for p in frame["candidate_positions"]]
                   for frame in (old, new, changed))
        logits = old["logits"].float(), new["logits"].float(), changed["logits"].float()
        assert all(torch.isfinite(tensor).all() for tensor in logits)
        argmax = [tensor.argmax(-1).tolist() for tensor in logits]
        same = None
        if not forked:
            for key in ("ids", "candidate_positions", "candidates"):
                assert old[key] == new[key], (index, key)
            delta = logits[1] - logits[0]
            l2 = delta.norm(dim=-1) / logits[0].norm(dim=-1).clamp_min(1e-12)
            swaps = []
            for pos, (a, b) in enumerate(zip(*argmax[:2], strict=True)):
                if a != b:
                    swaps.append(dict(query_row=pos, extend_top=a, grouped_top=b,
                                      extend_logits=[float(logits[0][pos, a]), float(logits[0][pos, b])],
                                      grouped_logits=[float(logits[1][pos, a]), float(logits[1][pos, b])]))
            same = dict(round=index, extend_submitted=old["submitted"], grouped_submitted=new["submitted"],
                        relative_l2_by_position=l2.tolist(), max_abs_by_position=delta.abs().amax(dim=-1).tolist(),
                        differing_argmax_rows=swaps)
            for row, count in enumerate(old["submitted"]):
                grouped_count = new["submitted"][row]
                if count != grouped_count or argmax[0][row * 4 + count - 1] != argmax[1][row * 4 + grouped_count - 1]:
                    first = row * 4 + min(count, grouped_count) - 1
                    effect = next(item for item in swaps if item["query_row"] == first)
                    margin = effect["extend_logits"][0] - effect["extend_logits"][1]
                    assert margin <= 0.25, ("large acceptance change", index, effect)
                    forked = True
            shared.append(same)

        for row, accepted in enumerate(new["submitted"]):
            keep = slice(row * 4, row * 4 + accepted)
            assert argmax[1][keep] == argmax[2][keep], (index, row, "committed argmax")
            assert torch.equal(logits[1][keep], logits[2][keep]), (index, row, "rejected suffix affected logits")
            assert new["candidates"][row][:accepted] == changed["candidates"][row][:accepted]
            assert all(a != b for a, b in zip(new["candidates"][row][accepted:],
                                              changed["candidates"][row][accepted:], strict=True))
            for phase in ("state_before", "state_after"):
                left, right = old[phase][row], new[phase][row]
                cursors = ("write_pos", "cache_base", "flush")
                if same is not None and (phase == "state_before" or old["submitted"][row] == accepted):
                    assert left["layers"]["0"] == right["layers"]["0"]
                    assert all(left[key] == right[key] for key in cursors)
                assert all(right[key] == changed[phase][row][key] for key in (*cursors, "layers"))
            accepts[accepted] += 1
            flushes[(new["state_before"][row]["flush"], accepted < 4)] += 1
        outcomes.append(dict(
            step=index, ids=new["ids"], candidate_positions=new["candidate_positions"],
            fixed_candidates=new["candidates"], poisoned_candidates=changed["candidates"],
            submitted=new["submitted"], prefix=new["prefix"], shape=new["shape"],
            layer_replays=new["attention_layer_replays"], grouped_before=new["state_before"],
            grouped_after=new["state_after"], poisoned_after=changed["state_after"],
            matched_input_logits=same, same_input_shadow_attention=new["shadow_attention"],
            poisoned_shadow_attention=changed["shadow_attention"],
            argmax_extend=argmax[0], argmax_grouped=argmax[1], argmax_poisoned=argmax[2],
        ))
    assert set(accepts) == {1, 2, 3, 4} and flushes[(1, True)] and flushes[(1, False)]
    attention = [layer for x in outcomes for mode in ("same_input_shadow_attention", "poisoned_shadow_attention")
                 for layer in x[mode]]
    peak_attention_l2 = max(x[0] for x in attention)
    assert len(attention) == 2 * TRACE_ROUNDS * len(LAYERS)
    assert peak_attention_l2 <= 0.01 and all(x[2] == 0 for x in attention), peak_attention_l2
    peak_l2 = max(max(x["relative_l2_by_position"]) for x in shared)
    assert peak_l2 <= 0.05, peak_l2
    result = dict(
        passed=True, shared_rounds=len(shared), request_rounds=2 * len(outcomes),
        checked_logits_rows=8 * len(shared), submitted_histogram=dict(accepts),
        differing_shared_accept_lengths=sum(a != b for x in shared
                                           for a, b in zip(x["extend_submitted"], x["grouped_submitted"], strict=True)),
        left_frozen_trajectory=forked,
        request_rounds_with_flush=sum(n for (flag, _), n in flushes.items() if flag),
        request_rounds_with_flush_and_rejection=flushes[(1, True)],
        request_rounds_with_rejection=sum(n for count, n in accepts.items() if count < 4),
        max_relative_logits_l2=peak_l2,
        max_logits_abs=max(max(x["max_abs_by_position"]) for x in shared),
        all_logit_argmax_changes=sum(len(x["differing_argmax_rows"]) for x in shared),
        max_same_qkv_attention_relative_l2=peak_attention_l2,
        max_same_qkv_attention_abs=max(x[1] for x in attention),
        same_qkv_layer_comparisons=len(attention),
        per_request_rollbacks_equal=True, poisoned_committed_logits_bitwise_equal=True,
        history="Exact live physical indices equal every request's full prefix mapping.",
        rows=outcomes,
    )
    write(root / "qualification.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=2), flush=True)


def first_difference(left, right):
    for index, (a, b) in enumerate(zip(left, right), 1):
        if a != b:
            return index
    return min(len(left), len(right)) + 1 if len(left) != len(right) else None


def timing(root, pairs):
    from long_summary import load_rounds, metrics, windows

    report = []
    comparison = []
    ref = None
    prompt_lengths = None
    divergences = []
    for left, right in pairs:
        measured = []
        candidates = []
        for name, route in ((left, "extend"), (right, "grouped")):
            folder = completed(root, name, route)
            manifest = read(folder, "manifest.json")
            inputs = manifest["inputs"]
            signature = {k: manifest[k] for k in ("argv", "inputs", "input_manifest_sha", "gpu_uuid",
                                                   "model_files", "checkpoint", "source_sha256", "batch",
                                                   "max_new_tokens", "torch", "sglang", "triton")}
            if ref is None:
                ref = signature
                prompt_lengths = [x["prompt_tokens"] for x in inputs]
            assert signature == ref, name
            requests = read(folder, "requests.json")
            assert len(requests) == 2 and all(x["output_tokens"] == manifest["max_new_tokens"] == 8192
                                               for x in requests)
            candidates.append(requests)
            regions, full = windows(load_rounds(folder), set(manifest["rids"]))
            regions["full"] = full
            profile = manifest["profile"]
            assert all(regions.values())
            rows = {}
            for segment, frames in regions.items():
                row = metrics(frames, 2, profile)
                item = dict(attempt=name, route=route, profile=profile, window=segment,
                            rounds=row["rounds"], tokens=row["tokens"], tok_s=row["tokens_per_second"],
                            wall_ms_per_round=row["wall_ms"], submitted_per_req_round=row["tok_per_request_round"],
                            verify_ms=(row["gpu_ms_per_round"]["verify_forward"] if profile else None))
                report.append(item)
                rows[segment] = item
            measured.append(rows)
        old, new = measured
        assert old["early"]["profile"] == new["early"]["profile"]
        for window in old:
            a, b = old[window], new[window]
            def ratio(field):
                return b[field] / a[field]

            comparison.append(dict(
                extend_attempt=left, grouped_attempt=right, profile=a["profile"], window=window,
                throughput_ratio=ratio("tok_s"), round_time_ratio=ratio("wall_ms_per_round"),
                commit_ratio=ratio("submitted_per_req_round"),
                verify_ratio=ratio("verify_ms") if a["profile"] else None,
            ))
        divergences.append(dict(
            extend_attempt=left, grouped_attempt=right,
            requests=[dict(case_id=a["case_id"], first_different_output_token=first_difference(a["output_ids"], b["output_ids"]),
                           output_hash_extend=a["output_sha256"], output_hash_grouped=b["output_sha256"],
                           verify_rounds_extend=a["verify_rounds"], verify_rounds_grouped=b["verify_rounds"])
                      for a, b in zip(*candidates, strict=True)],
        ))
    medians = {}
    for index in ("early", "late", "full"):
        timing_rows = [r for r in comparison if r["window"] == index and not r["profile"]]
        event_rows = [r for r in comparison if r["window"] == index and r["profile"]]
        medians[index] = {
            "throughput_ratio_median": statistics.median(r["throughput_ratio"] for r in timing_rows),
            "throughput_ratio_range": [min(r["throughput_ratio"] for r in timing_rows),
                                       max(r["throughput_ratio"] for r in timing_rows)],
            "verify_ratio_median": statistics.median(r["verify_ratio"] for r in event_rows),
        }
    summary = dict(prompt_lengths=prompt_lengths, gpu_uuid=ref["gpu_uuid"], measurements=report,
                   paired=comparison, medians=medians, output_comparison=divergences)
    write(root / "summary.json", summary)
    with (root / "timing.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=report[0].keys())
        writer.writeheader()
        writer.writerows(report)
    print(json.dumps(summary, indent=2), flush=True)


def continuous(root, previous):
    from analyze import analyze_positions

    current = completed(root, "positions", "grouped", batch=1)
    reference = previous / "results/positions"
    old_manifest, new_manifest = (read(folder, "manifest.json") for folder in (reference, current))
    def actual_argv(manifest):
        argv = manifest["argv"].copy()
        for option in ("--model-path", "--speculative-draft-model-path"):
            index = argv.index(option) + 1
            argv[index] = str(Path(argv[index]).resolve(strict=True))
        return argv

    assert actual_argv(old_manifest) == actual_argv(new_manifest)
    for field in ("inputs", "input_manifest_sha", "gpu_uuid", "model_files", "checkpoint",
                  "source_sha256", "batch", "max_new_tokens", "torch", "sglang", "triton"):
        assert old_manifest[field] == new_manifest[field], field
    analyze_positions(root)
    old_table, new_table = (read(folder, "positions-summary.json") for folder in (previous, root))
    rows = []
    for old, new in zip(old_table, new_table, strict=True):
        assert old["horizon"] == new["horizon"]
        rows.append(dict(
            horizon=old["horizon"],
            extend=old,
            grouped=new,
            throughput_ratio=new["profile_scheduler_tok_s"] / old["profile_scheduler_tok_s"],
            verify_ratio=new["verify_gpu_ms"] / old["verify_gpu_ms"],
            commit_ratio=new["scheduler_committed_per_round"] / old["scheduler_committed_per_round"],
        ))
    old_request, new_request = (read(folder, "requests.json")[0] for folder in (reference, current))
    comparison = dict(
        windows=rows,
        extend_receipt=str(reference),
        grouped_receipt=str(current),
        first_different_output_token=first_difference(old_request["output_ids"], new_request["output_ids"]),
        extend_sha256=old_request["output_sha256"], grouped_sha256=new_request["output_sha256"],
        extend_verify_rounds=old_request["verify_rounds"], grouped_verify_rounds=new_request["verify_rounds"],
        device=new_manifest["gpu_uuid"], used_previous_extend_receipt=True,
    )
    write(root / "positions-comparison.json", comparison)
    print(json.dumps(comparison, indent=2), flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--qualify", action="store_true")
    parser.add_argument("--pair", nargs=2, action="append")
    parser.add_argument("--positions-reference", type=Path)
    args = parser.parse_args()
    if args.qualify:
        qualify(args.root)
    if args.pair:
        timing(args.root, args.pair)
    if args.positions_reference:
        continuous(args.root, args.positions_reference)


if __name__ == "__main__":
    main()
