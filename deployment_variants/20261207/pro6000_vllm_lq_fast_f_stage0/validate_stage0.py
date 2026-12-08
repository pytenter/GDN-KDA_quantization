"""Validate the GDN 8K, two-request shared-stage-0 model qualification."""

import argparse
from array import array
from hashlib import sha256
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROUNDS = 64
BATCH = 2
CORE = ("manifest.json", "timing.json", "model_replay.json", "exit.json")
PROTOCOL = (
    "model", "uuid", "context", "batch", "repeat", "steps", "warm_min", "max_new_tokens",
    "strategy", "precision", "vllm", "tilelang", "torch", "cuda", "author_commit",
    "author_source_sha256", "config", "model_files", "draft_files", "frozen_book_sha256",
    "model_runner", "prefill_policy", "diagnostic", "width", "gpu",
)
BASE_SOURCES = ("measure.py", "gdn_verify.py", "rift_vllm.py", "rift_indices.py",
                "rift_indexed_attention.py")
FAST_SOURCES = ("fast_rift.py", "grouped_draft_attention.py")
STAGE0_SOURCES = ("stage0_adapter.py", "grouped_stage0.py")


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def first_difference(left, right):
    return next((i for i, (a, b) in enumerate(zip(left, right)) if a != b),
                None if len(left) == len(right) else min(len(left), len(right)))


def per_request(frames, request_ids):
    split = {request: [] for request in request_ids}
    for frame in frames:
        assert frame.keys() <= split.keys(), "Unknown request in commit trace"
        for request, tokens in frame.items():
            assert isinstance(tokens, list) and all(isinstance(t, int) and t >= 0 for t in tokens)
            split[request].extend(tokens)
    return split


def actual_trace(manifest, timing, replay):
    warm, timed, accepted = (replay[name] for name in ("warm_frames", "timed_frames", "accepted_per_round"))
    requests = tuple(manifest["inputs"])
    assert len(requests) == BATCH
    assert len(timed) == len(accepted) == len(timing["per_round"]) == ROUNDS
    for i, frame in enumerate(timed):
        assert frame.keys() == set(requests) and all(1 <= len(tokens) <= 4 for tokens in frame.values())
        assert accepted[i] == {request: len(tokens) - 1 for request, tokens in frame.items()}
        assert sum(map(len, frame.values())) == timing["per_round"][i]
    prefix = per_request(warm, requests)
    output = per_request(timed, requests)
    assert timing["outputs"].keys() == set(requests)
    for request, tokens in output.items():
        row = timing["outputs"][request]
        assert len(prefix[request]) == row["start"] >= manifest["warm_min"]
        assert row["count"] == len(tokens)
        assert row["sha256"] == sha256(array("I", tokens).tobytes()).hexdigest()
    assert timing["committed"] == sum(map(len, output.values())) == sum(timing["per_round"])
    return {request: prefix[request] + output[request] for request in requests}


def delta(first, last, field, expected):
    a, b = first[field], last[field]
    actual = [y - x for x, y in zip(a, b)]
    assert len(a) == len(b) == 3 and actual == [expected] * 3, (field, a, b)
    return actual


def actual_path(timing):
    assert timing["active_rows"] == [[BATCH, BATCH * 4, ROUNDS]] and timing["preemptions"] == 0
    assert timing["graph_replays_per_round"] == [4] * ROUNDS
    assert timing["graph_replays"] == 4 * ROUNDS
    first, last = (timing[key] for key in ("selection_before", "selection_after"))
    assert first["budget"] == last["budget"] == 2048 and first["initial"] == last["initial"] == BATCH
    assert first["dense_decode_reads"] == last["dense_decode_reads"]
    assert first["prefill_reads"] == last["prefill_reads"]
    graph_a, graph_b = first["draft_graph"], last["draft_graph"]
    assert graph_a["captures"] == graph_b["captures"] == [1] * 3
    assert graph_b["read_layout"] == graph_a["read_layout"] == "paged_per_head_2k"
    indexed = delta(graph_a, graph_b, "indexed_forwards", ROUNDS)
    replays = delta(graph_a, graph_b, "replays", ROUNDS)
    bounded = delta(first, last, "history_budget_reads", BATCH * ROUNDS)
    reads = delta(first, last, "decode_reads", ROUNDS)
    assert graph_b["enabled"] and graph_b["probability_residual"] is False
    expected_read = dict(step=2, requests=2, indexed_width=2052, kv_heads=4, grid_rows=2)
    assert last["last_read"] == expected_read
    assert first["target_layer"] == last["target_layer"] and ".layers.31." in last["target_layer"]
    refresh = last["last_refresh"]
    assert last["refreshes"] > first["refreshes"] and refresh["source"] == "target"
    assert refresh["target_layer"] == last["target_layer"]
    assert refresh["query_position"] == refresh["history"] - 1
    assert refresh["selected"] == 1024 and refresh["selected_shape"] == [4, 1024]
    assert 0 <= refresh["selected_min"] <= refresh["selected_max"] < refresh["history"] - 1024
    assert len(bytes.fromhex(refresh["selected_sha256"])) == 32
    return dict(target_graph_replays=timing["graph_replays"] - sum(replays), draft_graph_replays=replays,
                indexed_forwards=indexed, per_stage_reads=reads, full_budget_reads=bounded,
                timed_dense_fallback_reads=last["dense_decode_reads"] - first["dense_decode_reads"],
                refreshes=last["refreshes"] - first["refreshes"], last_refresh=refresh,
                first_graph=graph_a, last_graph=graph_b)


def load(folder):
    manifest, timing, replay, closure = (read(folder / name) for name in CORE)
    assert closure["returncode"] == 0, (folder, closure["returncode"])
    assert closure["argv"] and all(isinstance(value, str) for value in closure["argv"])
    assert (manifest["model"], manifest["context"], manifest["batch"], manifest["precision"],
            manifest["strategy"], manifest["repeat"], manifest["steps"], manifest["warm_min"],
            manifest["width"]) == ("gdn", 8192, BATCH, "lq", "F", 0, ROUNDS, 16, 4)
    assert manifest["followup"]["variant"] == "fast_f" and manifest["followup"]["qualification"]
    assert manifest["diagnostic"] is False
    assert manifest["config"]["compilation_config"]["cudagraph_mode"] == "FULL_DECODE_ONLY"
    assert manifest["config"]["speculative_config"]["method"] == "mtp"
    assert manifest["config"]["speculative_config"]["num_speculative_tokens"] == 3
    flat = actual_trace(manifest, timing, replay)
    path = actual_path(timing)
    return manifest, replay, flat, path


def stage0_binding(folder, manifest, path):
    config = manifest["stage0_benchmark"]
    assert config["variant"] == "shared_f"
    for name in STAGE0_SOURCES:
        assert config["source_sha256"][name] == digest(HERE / name), ("stage0 source mismatch", name)
    receipt = read(folder / "stage0_kernel.json")
    assert receipt["implementation"] == "grouped_stage0.indexed_attention"
    assert receipt["source_sha256"] == config["source_sha256"]["grouped_stage0.py"]
    expected = dict(requests=2, packed=8, heads=16, kv_heads=4, width=2052)
    [capture] = receipt["capture_calls"]
    assert all(capture[name] == value for name, value in expected.items()), capture
    for phase, graph in (("before", path["first_graph"]), ("after", path["last_graph"])):
        assert receipt[phase]["indexed_forwards"] == graph["indexed_forwards"][0]
        assert receipt[phase]["replays"] == graph["replays"][0]
    assert receipt["after"]["indexed_forwards"] - receipt["before"]["indexed_forwards"] == ROUNDS
    return receipt


def bind(path, names):
    return dict(path=str(path), sha256={name: digest(path / name) for name in names})


def compare(reference, candidate):
    ref_model, ref_trace, ref_flat, ref_path = load(reference)
    got_model, got_trace, got_flat, got_path = load(candidate)
    assert ref_model.get("stage0_benchmark", {}).get("variant", "fast_f") == "fast_f"
    assert all(ref_model[key] == got_model[key] for key in PROTOCOL), "Model or benchmark protocol changed"
    assert list(ref_model["inputs"].items()) == list(got_model["inputs"].items()), "Frozen inputs changed"
    assert all(ref_model["adaptation_sha256"][name] == got_model["adaptation_sha256"][name]
               for name in BASE_SOURCES), "Target or selection source changed"
    assert all(ref_model["followup"]["files"][name] == got_model["followup"]["files"][name]
               for name in FAST_SOURCES), "Existing fast F source changed"
    receipt = stage0_binding(candidate, got_model, got_path)

    align = {}
    for request in ref_flat:
        a, b = ref_flat[request], got_flat[request]
        common = min(len(a), len(b))
        differing_token = first_difference(a[:common], b[:common])
        align[request] = dict(reference_tokens=len(a), candidate_tokens=len(b), common_tokens=common,
                              first_differing_token=differing_token,
                              reference_token=None if differing_token is None else a[differing_token],
                              candidate_token=None if differing_token is None else b[differing_token])
    first = {name: first_difference(ref_trace[name], got_trace[name]) for name in ref_trace}
    prefix_exact = all(row["first_differing_token"] is None for row in align.values())
    tokens_exact = prefix_exact and all(row["reference_tokens"] == row["candidate_tokens"] for row in align.values())
    round_exact = all(n is None for n in first.values())
    i = first["accepted_per_round"]
    acceptance = None if i is None else dict(round_zero_based=i,
                 reference=ref_trace["accepted_per_round"][i], candidate=got_trace["accepted_per_round"][i],
                 reference_commits=ref_trace["timed_frames"][i], candidate_commits=got_trace["timed_frames"][i])
    ending = (ref_path["last_refresh"], got_path["last_refresh"])
    selection_exact = ref_path["refreshes"] == got_path["refreshes"] and ending[0] == ending[1]
    if not prefix_exact:
        outcome = "target_token_divergence"
    elif not tokens_exact:
        outcome = "same_target_prefix_different_extent"
    elif not round_exact:
        outcome = "same_target_output_different_round_partition"
    else:
        outcome = "exact_replay"
    return dict(model="gdn", context=8192, batch=BATCH, rounds=ROUNDS, outcome=outcome,
                qualified=round_exact and tokens_exact and selection_exact,
                target_common_prefix_exact=prefix_exact, target_full_output_exact=tokens_exact,
                commit_and_accepted_replay_exact=round_exact, first_differing_round=first,
                target_tokens_by_request=align, first_acceptance_difference=acceptance,
                last_selection_same_history=ending[0]["history"] == ending[1]["history"],
                last_selection_exact=selection_exact, reference_path=ref_path, candidate_path=got_path,
                stage0_kernel=receipt, originals=dict(reference=bind(reference, CORE),
                    candidate=bind(candidate, (*CORE, "stage0_kernel.json"))),
                validator_sha256=digest(Path(__file__)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = compare(args.reference, args.candidate)
    write(args.out, result)
    print(result["outcome"], "PASS" if result["qualified"] else "FAIL", args.out)
    if not result["qualified"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
