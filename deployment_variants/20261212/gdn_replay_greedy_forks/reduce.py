"""Cross-check archive, short traces, and fixed-candidate fork evidence."""

from argparse import ArgumentParser
from array import array
from hashlib import sha256
import json
from pathlib import Path


ROUTES = ("extend", "grouped")
BATCHES = ("b2", "b1")
ATTENTION = tuple(range(3, 32, 4))
RECURRENT = tuple(i for i in range(32) if i not in ATTENTION)


def read(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def checked(root, name, archived):
    p = root / "results" / name
    a = root / "archive" / archived
    exit_status = int((root / "ops" / f"{name}.exit").read_text())
    if exit_status:
        recovery = read(root / "ops" / f"{name}.metadata-recovery.json")
        assert recovery["actual_exit"] == exit_status == 1
        assert recovery["status"] == "diagnostic_complete_metadata_write_failed"
        for file, expected in recovery["sha256"].items():
            assert sha256((root / file).read_bytes()).hexdigest() == expected, file
    assert read(p / "complete.json")["passed"] and read(a / "complete.json")["passed"], name
    manifest, old = read(p / "manifest.json"), read(a / "manifest.json")
    for key in ("input_manifest_sha", "inputs", "batch", "sglang", "torch", "triton", "cuda", "gpu_uuid",
                "checkpoint", "model_files", "target_fp32", "shared_native_mtp", "seed", "top_k", "temperature",
                "top_p", "ignore_eos", "source_sha256", "max_new_tokens", "requested_kv_tokens"):
        assert manifest[key] == old[key], (name, key)
    def argv(model):
        args = model["argv"].copy()
        for key in ("--model-path", "--speculative-draft-model-path"):
            i = args.index(key) + 1
            args[i] = str(Path(args[i]).resolve(strict=True))
        return args
    assert argv(manifest) == argv(old), name
    assert read(p / "physical.json")["available_kv_tokens"] == read(a / "physical.json")["available_kv_tokens"]
    physical = read(p / "physical.json")["physical"]
    assert physical["periodic_replay"] and not physical["snapshot"] and physical["ring_length"] == 16
    assert physical["buffers"]["temporal"]["dtype"] == "torch.float32"
    assert physical["state_kv_dtype"] == "torch.bfloat16"
    path = read(p / "target-path.json")
    expect = name.split("-")[1]
    assert path["route"] == expect and path["split_count"] == (16 if expect == "grouped" else None)
    if expect == "grouped":
        assert path["partial_dtype"] == "torch.float32"
    assert all(x["query_dtype"] == x["kv_dtype"] == "torch.bfloat16" for x in path["dispatch_shapes"])
    assert {x["layer"] for x in path["dispatch_shapes"] if x["batch"] == manifest["batch"]} == set(ATTENTION)
    output = read(p / "requests.json")
    archive = read(a / "requests.json")
    signature = {x["rid"]: x["output_ids"] for x in output}
    observed = read(p / "probe.json")["observed_output"]
    for current, original in zip(output, archive, strict=True):
        rid = current["rid"]
        assert rid == original["rid"] and current["case_id"] == original["case_id"]
        assert signature[rid] == observed[rid][:current["output_tokens"]]
        for record in (current, original):
            assert sha256(array("I", record["output_ids"]).tobytes()).hexdigest() == record["output_sha256"]
    return p, output, archive, rows(p / "verify.jsonl")


def first_difference(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b), 1) if x != y), None)


def round_for(trace, rid, token):
    for frame in trace:
        if rid not in frame["ids"]:
            continue
        i = frame["ids"].index(rid)
        before = frame["output_before"][i]
        count = len(frame["sampling"][i]["submitted_ids"])
        if before < token <= before + count:
            return frame, i, token - before - 1
    raise ValueError((rid, token))


def checkpoint_differences(a, b):
    result = {}
    for key in ("checkpoint", "conv", "valid_ring"):
        result[key] = [layer for layer, x, y in zip(RECURRENT, a["layers"], b["layers"], strict=True) if x[key] != y[key]]
    result["cursors"] = [[d[k] for k in ("write_pos", "cache_base", "flush")] for d in (a, b)]
    return result


def tensor_errors(a, b, query=None):
    from detail import error

    if a is None or b is None:
        assert a is b
        return None
    if query is not None:
        a, b = a[query], b[query]
    return error(b, a)


def matched_pair(a, b, rid, token):
    import torch
    from detail import error

    assert all(a[k] == b[k] for k in ("ids", "positions", "prefix_sha256", "candidate_ids", "graph"))
    index = a["ids"].index(rid)
    # The query consumes the candidate at its row and predicts the NEXT token.
    row = next(x["logits_row"] for x in a["logit_rows"]
               if x["logits_row"] // 4 == index and x["predicted_output_index"] == token)
    layers = []
    for layer, x in a["layer_outputs"].items():
        y = b["layer_outputs"][layer]
        layers.append(dict(
            layer=layer, full_output=tensor_errors(x["output"], y["output"]),
            row={k: tensor_errors(z, y[k], row) for k, z in x.items()},
        ))
    attention = {}
    for layer, left in a["attention"].items():
        right = b["attention"][layer]
        attention[layer] = dict(
            tensors={key: tensor_errors(left[key], right[key]) for key in ("q", "k", "v", "out")},
            affected_query=tensor_errors(left["out"], right["out"], row),
            history=[left["prefix"][index], right["prefix"][index]],
            explicit_mask=[left["explicit_mask"], right["explicit_mask"]],
        )
        if "same_inputs" in left and "same_inputs" in right:
            attention[layer]["kernel_replays"] = [
                {key: branch[key] for key in ("bitwise_reproduces_live_branch", "same_inputs", "high_precision_heads")}
                for branch in (left, right)
            ]
    logits = []
    for i, (x, y) in enumerate(zip(a["logit_rows"], b["logit_rows"], strict=True)):
        tokens = {x["top1"], x["top2"], y["top1"], y["top2"]}
        if x["proposal"] is not None:
            assert x["proposal"] == y["proposal"]
            tokens.add(x["proposal"])
        logits.append(dict(
            extend=x, grouped=y,
            common_token_logits={k: [float(a["full_logits"][i, k]), float(b["full_logits"][i, k])]
                                 for k in sorted(tokens)},
            diff=error(b["full_logits"][i], a["full_logits"][i]),
        ))
    assert torch.isfinite(a["full_logits"]).all() and torch.isfinite(b["full_logits"]).all()
    return dict(
        disputed_row=row, matching_prefix=a["prefix_sha256"], positions=a["positions"],
        candidates=a["candidate_ids"], extend_sampling=a["sampling"], grouped_sampling=b["sampling"],
        rows=logits, layers=layers, attention=attention,
        first_unequal_layer=next((r["layer"] for r in layers if r["full_output"]["different"]), None),
        first_unequal_layer_at_disputed_query=next((r["layer"] for r in layers if r["row"]["output"]["different"]), None),
        before_state=[checkpoint_differences(x, y) for x, y in zip(a["state_before"], b["state_before"], strict=True)],
        after_state=[checkpoint_differences(x, y) for x, y in zip(a["state_after"], b["state_after"], strict=True)],
    )


def load_probe(folder, point):
    import torch

    return torch.load(folder / f"{point}.pt", weights_only=True, map_location="cpu")


def next_round(folder):
    old, new = (load_probe(folder, point) for point in ("fork", "following"))
    assert old["ids"] == new["ids"] and old["round"] + 1 == new["round"]
    result = []
    for i, (previous, following) in enumerate(zip(old["state_after"], new["state_before"], strict=True)):
        count = len(old["sampling"][i]["submitted_ids"])
        # The next query consumes the target's bonus/correction. It was
        # returned to the caller but has not entered the recurrent state yet.
        assert new["candidate_ids"][i][0] == old["sampling"][i]["submitted_ids"][-1]
        assert new["positions"][i][0] == old["positions"][i][0] + count
        assert new["attention"][3]["prefix"][i]["history"] == new["positions"][i][0]
        assert previous == following
        result.append(dict(
            cursor_before=[old["state_before"][i][k] for k in ("write_pos", "cache_base", "flush")],
            cursor_after=[previous[k] for k in ("write_pos", "cache_base", "flush")],
            next_query=new["positions"][i][0], next_root=new["candidate_ids"][i][0],
            tentative_positions=old["positions"][i], target_state_equal_before_following=True,
        ))
    return result


def report(root, final):
    result = {}
    needed = []
    for tag in BATCHES:
        names = [f"{tag}-{route}" for route in ROUTES]
        old, new = (checked(root, name, name) for name in names)
        differing = []
        for latest_old, latest_new, saved_old, saved_new in zip(old[1], new[1], old[2], new[2], strict=True):
            a, b, c, d = (record["output_ids"] for record in (latest_old, latest_new, saved_old, saved_new))
            differing.append(dict(
                id=latest_old["case_id"], rid=latest_old["rid"], prompt_tokens=latest_old["prompt_tokens"],
                natural_fork=first_difference(a, b), archived_fork=first_difference(c, d),
                archived_prefix_first_mismatch=[first_difference(a, c), first_difference(b, d)],
                full_short_matches_archive=[a == c[:len(a)], b == d[:len(b)]],
                archive_ids_around_fork=None,
            ))
            diff = differing[-1]["archived_fork"]
            if diff:
                differing[-1]["archive_ids_around_fork"] = [v[diff - 3:diff + 2] for v in (c, d)]
        d = next(row for row in differing if row["archived_fork"] is not None)
        token, rid = d["natural_fork"], d["rid"]
        if token is None:
            raise ValueError(f"{tag} did not reproduce a fork within the short run")
        a, i, offset_a = round_for(old[3], rid, token)
        b, j, offset_b = round_for(new[3], rid, token)
        common = all(a[key] == b[key] for key in ("positions", "prefix_sha256", "ids"))
        assert common, (tag, "fork is in unmatched verify frames")
        assert i == j
        prior = {tuple(row["prefix_sha256"]): row for row in new[3] if row["round"] <= b["round"]}
        early_drafts = [(x, prior.get(tuple(x["prefix_sha256"]))) for x in old[3] if x["round"] <= a["round"]]
        early_drafts = [(x, y) for x, y in early_drafts if y is not None and x["candidate_ids"] != y["candidate_ids"]]
        earlier_acceptance_differences = []
        matched_before = 0
        for x in old[3]:
            if x["round"] >= a["round"]:
                break
            y = prior.get(tuple(x["prefix_sha256"]))
            if y is not None:
                matched_before += 1
                counts = [[z["accepted_drafts"] for z in v["sampling"]] for v in (x, y)]
                if counts[0] != counts[1]:
                    earlier_acceptance_differences.append(dict(rounds=[x["round"], y["round"]], counts=counts))
        case = dict(
            outputs=differing, fork_extend=a, fork_grouped=b, common_prefix=common,
            submitted_at_fork=[a["sampling"][i]["submitted_ids"][offset_a], b["sampling"][j]["submitted_ids"][offset_b]],
            submission_sources=[a["sampling"][i]["submission_sources"][offset_a], b["sampling"][j]["submission_sources"][offset_b]],
            earliest_candidate_difference=None if not early_drafts else [
                {k: x[k] for k in ("positions", "output_before", "round", "candidate_ids", "sampling")}
                for x in early_drafts[0]
            ],
            matched_rounds_before_fork=matched_before,
            earlier_acceptance_differences=earlier_acceptance_differences,
        )
        same = a["candidate_ids"] == b["candidate_ids"]
        if a["point"] != "fork" or b["point"] != "fork":
            raise ValueError(f"{tag} actual fork moved. Target trace output counts {a['output_before']}.")
        first_a, first_b = (load_probe(p, "first") for p in (old[0], new[0]))
        initial_token = first_a["output_before"][i] + 1
        case["first_verify"] = matched_pair(first_a, first_b, rid, initial_token)
        case["state_transition"] = [next_round(p) for p in (old[0], new[0])]
        if same:
            case["fixed_candidate_pairs"] = {
                "natural": matched_pair(load_probe(old[0], "fork"), load_probe(new[0], "fork"), rid, token)
            }
            plan = root / "ops" / f"{tag}-fixed-candidates.json"
            write(plan, {k: a[k] for k in ("ids", "positions", "candidate_ids", "prefix_sha256")})
            forces = []
            for route, live in zip(ROUTES, (old, new), strict=True):
                name = f"{tag}-{route}-fixed"
                needed.append([name, "speed32" if tag == "b2" else "aime30", route, str(plan)])
                if final:
                    import torch

                    forced = checked(root, name, f"{tag}-{route}")
                    assert (root / read(forced[0] / "probe.json")["forced_plan"]).resolve() == plan.resolve()
                    assert [r["output_ids"] for r in live[1]] == [r["output_ids"] for r in forced[1]]
                    native, fixed = (load_probe(p, "fork") for p in (live[0], forced[0]))
                    assert all(native[k] == fixed[k] for k in ("positions", "prefix_sha256", "candidate_ids", "sampling"))
                    assert torch.equal(native["full_logits"], fixed["full_logits"])
                    assert next_round(live[0]) == next_round(forced[0])
                    forces.append(fixed)
            if final:
                case["fixed_candidate_pairs"]["explicit"] = matched_pair(*forces, rid, token)
        else:
            case["fixed_candidate_pairs"] = {}
            for route, source, destination, live in (("extend", a, b, old), ("grouped", b, a, new)):
                variant = ROUTES[1 - ROUTES.index(route)]
                name = f"{tag}-{variant}-from-{route}"
                plan = root / "ops" / f"{name}.json"
                write(plan, {k: source[k] for k in ("ids", "positions", "candidate_ids", "prefix_sha256")})
                needed.append([name, "speed32" if tag == "b2" else "aime30", variant, str(plan)])
                if final:
                    forced, _, _, _ = checked(root, name, f"{tag}-{variant}")
                    assert destination["candidate_ids"] != source["candidate_ids"]
                    primary = load_probe(live[0], "fork")
                    crossed = load_probe(forced, "fork")
                    pair = (primary, crossed) if route == "extend" else (crossed, primary)
                    case["fixed_candidate_pairs"][route] = matched_pair(*pair, rid, token)
        result[tag] = case
    write(root / ("summary.json" if final else "natural.json"), result)
    write(root / "ops/cross-plan.json", needed)
    print(json.dumps({k: dict(
        outputs=v["outputs"], submissions=v["submitted_at_fork"], sources=v["submission_sources"],
        first_candidate_difference=v["earliest_candidate_difference"],
        fixed_candidates=sorted(v["fixed_candidate_pairs"]),
    ) for k, v in result.items()}, indent=2))


if __name__ == "__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--final", action="store_true")
    args = ap.parse_args()
    report(args.root, args.final)
