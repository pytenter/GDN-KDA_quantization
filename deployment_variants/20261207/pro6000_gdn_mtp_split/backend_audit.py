"""Isolate target attention in the width-four GDN LeapQuant-B replay."""

import argparse
from collections import Counter, defaultdict
from functools import wraps
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open() as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def keyed(path):
    result = {}
    for row in rows(path):
        key = row["request_id"], row["generated_tokens"]
        if key in result or row["target"] != "lq":
            raise ValueError(f"Duplicate row or wrong precision at {key} in {path}")
        result[key] = row
    if not result:
        raise ValueError(f"No rows in {path}")
    return result


def run(args):
    import runner

    if args.out.exists():
        raise FileExistsError(args.out)
    grouped = read(args.grouped / "manifest.json")
    if (grouped["precision"], grouped["strategy"], grouped["width"],
            grouped["target_verifier_benchmark"]["backend"]) != ("lq", "B", 4, "split"):
        raise ValueError("Expected the width-four LeapQuant-B grouped baseline")
    acceptance = args.grouped / "acceptance.jsonl"
    frozen = keyed(acceptance)
    batch = grouped["batch"]
    runner.base.configure("lq")

    import torch
    from target_adapter import LAYERS, TARGET_NAME, install as install_target_dispatch
    from vllm.forward_context import get_forward_context
    from vllm.v1.attention.backends.flash_attn import FlashAttentionImpl
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner

    if torch.cuda.device_count() != 1 or str(torch.cuda.get_device_properties(0).uuid) != grouped["uuid"]:
        raise RuntimeError("The single visible CUDA device must match the archived grouped baseline")
    split_case = runner.base.six_case.split_case
    original_run = split_case.run
    original_forward = FlashAttentionImpl.forward
    original_dispatch = GPUModelRunner._determine_batch_execution_and_padding
    captured = {}
    dispatch_receipt = None

    def run_fa2(config):
        nonlocal dispatch_receipt
        assert config.variant == "full_b" and config.backend == "split"
        # Keep the existing exclusion of four-token prefill chunks from the
        # verify graph. Change attention only inside the same dispatch policy.
        dispatch_receipt = install_target_dispatch(batch)
        FlashAttentionImpl.forward = capture
        config.backend = "fa2"
        return original_run(config)

    @wraps(original_forward)
    def capture(self, layer, query, key, value, kv_cache, attn_metadata, output, *pos, **kwargs):
        if torch.cuda.is_current_stream_capturing():
            matching_layer = TARGET_NAME.search(layer.layer_name)
            if matching_layer and attn_metadata is not None and attn_metadata.max_query_len == 4:
                context = get_forward_context()
                descriptor = context.batch_descriptor
                if descriptor is not None and descriptor.uniform and descriptor.num_reqs == batch:
                    assert context.cudagraph_runtime_mode.name == "FULL"
                    assert self.vllm_flash_attn_version == 2
                    assert attn_metadata.causal and query.dtype == kv_cache.dtype == torch.bfloat16
                    assert descriptor.num_tokens == attn_metadata.num_actual_tokens == batch * 4
                    assert attn_metadata.query_start_loc.shape == (batch + 1,)
                    captured[int(matching_layer[1])] = dict(query_shape=list(query.shape),
                                                             widths=4, backend="native_fa2")
        return original_forward(self, layer, query, key, value, kv_cache, attn_metadata, output,
                                *pos, **kwargs)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="fa2-plan-", dir=args.out.parent) as temp:
        plan = Path(temp) / "plan.jsonl"
        runner.write_rows(plan, (dict(row, h="lq", history="lq", position_policy="native")
                                 for row in frozen.values()))
        argv = [str(Path(runner.__file__)), "score", "--target", "lq", "--strategy", "B",
                "--reference", str(args.reference), "--allowlist", str(acceptance), "--plan", str(plan),
                "--out", str(args.out), "--batch", str(batch), "--steps", str(grouped["steps"])]
        if args.base is not None:
            argv.extend(["--base", str(args.base)])
        with (patch.object(split_case, "run", run_fa2), patch.object(FlashAttentionImpl, "forward", original_forward),
              patch.object(GPUModelRunner, "_determine_batch_execution_and_padding", original_dispatch),
              patch.object(sys, "argv", argv)):
            runner.main()
        (args.out / "plan.jsonl").write_bytes(plan.read_bytes())

    assert set(captured) == set(LAYERS), captured
    dispatch = dispatch_receipt()
    assert not dispatch["layers"], dispatch  # No grouped target forward ran.
    expected_dispatch = read(args.grouped / "target_verifier.json")["after"]
    assert dispatch["prefill_graph_exclusions"] == expected_dispatch["prefill_graph_exclusions"]
    manifest_path = args.out / "manifest.json"
    manifest = read(manifest_path)
    assert manifest["target_verifier_benchmark"]["backend"] == "fa2"
    for field in ("uuid", "model", "precision", "strategy", "context", "batch", "width", "steps", "config",
                  "inputs", "model_files", "draft_files", "vllm", "tilelang", "torch", "cuda", "author_commit",
                  "author_source_sha256", "adaptation_sha256", "frozen_book_sha256", "prefill_policy"):
        assert manifest[field] == grouped[field], field
    manifest["six_group"]["target_verifier"] = "native_fa2"
    manifest["backend_audit"] = dict(
        source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        baseline_manifest_sha256=sha256((args.grouped / "manifest.json").read_bytes()).hexdigest(),
        baseline_acceptance_sha256=sha256(acceptance.read_bytes()).hexdigest(),
        forced_plan_sha256=sha256((args.out / "plan.jsonl").read_bytes()).hexdigest(),
        prefill_graph_exclusions=dispatch["prefill_graph_exclusions"],
        captured_target_layers=captured,
    )
    runner.base.six_case.measure.save(manifest_path, manifest)


def compare(fa2, grouped, ordinary, continuation):
    if set(fa2) != set(grouped):
        raise ValueError("FA2 and grouped verification must score the same frozen roots")
    counts = defaultdict(Counter)
    examples = []
    for (case, position), split in grouped.items():
        original = fa2[case, position]
        for field in ("proposed", "prefix_sha256"):
            if original[field] != split[field]:
                raise ValueError(f"Different {field} at {(case, position)}")
        if len(split["proposed"]) != 3 or any(len(row["target_top1"]) != 4 for row in (split, original)):
            raise ValueError(f"Expected three proposals and four validation positions at {(case, position)}")
        for clock in ("all", "inferred_edge" if (position - 1) % 16 + 4 >= 16 else "inferred_interior"):
            counts[clock]["four_position_rounds"] += 1
            counts[clock]["verify_round_accepts_equal"] += original["accepted"] == split["accepted"]
            counts[clock]["verify_top1_all_four_equal"] += original["target_top1"] == split["target_top1"]

        for offset, (fa2_top, split_top) in enumerate(zip(original["target_top1"], split["target_top1"])):
            if offset:
                previous = position + offset - 1
                if previous >= len(continuation[case]) or split["proposed"][offset - 1] != continuation[case][previous]:
                    break
            ordinary_row = ordinary.get((case, position + offset))
            if ordinary_row is None:
                counts["all"]["missing_ordinary_positions"] += 1
                break
            if not offset and ordinary_row["prefix_sha256"] != split["prefix_sha256"]:
                raise ValueError(f"Ordinary prefix does not match {(case, position)}")
            top = ordinary_row["top1"]
            labels = ["all", "root" if not offset else "later",
                      "inferred_edge" if (position - 1) % 16 + 4 >= 16 else "inferred_interior"]
            candidate = split["proposed"][offset] if offset < 3 else None
            for label in labels:
                result = counts[label]
                result["compared_positions"] += 1
                result["fa2_matches_grouped"] += fa2_top == split_top
                result["fa2_matches_ordinary"] += fa2_top == top
                result["grouped_matches_ordinary"] += split_top == top
                result["ordinary_matches_only_fa2"] += fa2_top == top != split_top
                result["ordinary_matches_only_grouped"] += split_top == top != fa2_top
                if candidate is not None:
                    result["candidate_decisions"] += 1
                    result["fa2_decision_matches_ordinary"] += (candidate == fa2_top) == (candidate == top)
                    result["grouped_decision_matches_ordinary"] += (candidate == split_top) == (candidate == top)
            if (fa2_top != top or split_top != top) and len(examples) < 32:
                examples.append(dict(request_id=case, generated_tokens=position, offset=offset, ordinary=top,
                                     fa2=fa2_top, grouped=split_top, candidate=candidate,
                                     margins=dict(ordinary=ordinary_row["top1_margin"],
                                                  fa2=original["target_top1_margin"][offset],
                                                  grouped=split["target_top1_margin"][offset])))
    return dict(roots=len(grouped), requests=len({case for case, _ in grouped}), comparison=counts,
                examples=examples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    execute = commands.add_parser("run")
    execute.add_argument("--base", type=Path)
    report = commands.add_parser("compare")
    report.add_argument("--fa2", type=Path, required=True)
    report.add_argument("--ordinary", type=Path, required=True)
    for command in (execute, report):
        command.add_argument("--grouped", type=Path, required=True)
        command.add_argument("--reference", type=Path, required=True)
        command.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "run":
        return run(args)
    receipt = read(args.fa2 / "manifest.json")["backend_audit"]
    grouped_manifest = args.grouped / "manifest.json"
    grouped_acceptance = args.grouped / "acceptance.jsonl"
    assert receipt["baseline_manifest_sha256"] == sha256(grouped_manifest.read_bytes()).hexdigest()
    assert receipt["baseline_acceptance_sha256"] == sha256(grouped_acceptance.read_bytes()).hexdigest()
    result = compare(keyed(args.fa2 / "acceptance.jsonl"), keyed(grouped_acceptance),
                     keyed(args.ordinary), read(args.reference)["generated"])
    result["input_sha256"] = {str(path.name): sha256(path.read_bytes()).hexdigest()
                              for path in (args.reference, args.ordinary)}
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
