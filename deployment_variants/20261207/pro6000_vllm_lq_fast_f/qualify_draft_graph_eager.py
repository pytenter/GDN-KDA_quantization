"""Isolate the compensated Ling draft graph from its grouped attention math."""

import argparse
from collections import Counter
from hashlib import sha256
import os
from pathlib import Path
import sys
from types import SimpleNamespace

from run_case import HERE, measure, read
from suite import same_inputs


RAW = ("manifest.json", "timing.json", "model_replay.json", "target_mla_graph.json")
SOURCE = ("fast_rift.py", "grouped_draft_attention.py")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load_reference(path, variant):
    assert read(path / "exit.json")["returncode"] == 0
    manifest, timing, replay, target = (read(path / name) for name in RAW)
    assert manifest["followup"]["variant"] == variant and manifest["followup"]["qualification"]
    assert (manifest["model"], manifest["precision"], manifest["context"], manifest["batch"],
            manifest["repeat"], manifest["steps"], manifest["warm_min"]) == ("kda", "lq", 4096, 2, 0, 64, 16)
    assert timing["active_rows"] == [[2, 8, 64]] and timing["preemptions"] == 0
    assert timing["graph_replays_per_round"] == [4 if variant == "fast_f" else 1] * 64
    assert target["after"]["rounds"] - target["before"]["rounds"] == 64
    if variant == "fast_f":
        assert all(manifest["followup"]["files"][name] == digest(HERE / name) for name in SOURCE), (
            "Graph receipt must use the same fast draft and grouped attention source")
        after = timing["selection_after"]["draft_graph"]
        assert after["probability_residual"] and after["captures"] == [1, 1, 1]
    return manifest, timing, replay


def record_run(args):
    os.environ.update(VLLM_USE_V2_MODEL_RUNNER="0", VLLM_ENABLE_V1_MULTIPROCESSING="0",
                      VLLM_PLUGINS="", VLLM_WORKER_MULTIPROC_METHOD="spawn",
                      FLASHINFER_CUDA_ARCH_LIST="12.0a", VLLM_USE_FLASHINFER_SAMPLER="0",
                      HF_HUB_OFFLINE="1", VLLM_GDN_DECODE_KERNEL="triton")
    import torch
    from vllm.v1.engine.llm_engine import LLMEngine

    import rift_vllm
    from fast_rift import DraftBuffers, FastTargetGuided, install_target_guided
    from kda_mla_graph import install_causal_mla_graph
    from rift_indices import paged_slots, visible_positions

    mla = install_causal_mla_graph()
    before, frames, measured_indices = {}, [], []
    old_execute, old_indices = FastTargetGuided.execute, DraftBuffers.indices
    old_reset, old_step = torch.cuda.reset_peak_memory_stats, LLMEngine.step
    old_install, old_warm = rift_vllm.install_target_guided, measure.WARM

    def eager(self, native_forward, kwargs, step, shape):
        return native_forward(**kwargs)

    def audited_indices(self, keys, step):
        logical, physical, requests = old_indices(self, keys, step)
        if "frame" in before:
            expected = visible_positions(self.history, self.history + step, self.remote)
            expected_slots = paged_slots(self.table, expected, keys.shape[1])
            torch.testing.assert_close(logical.long(), expected, atol=0, rtol=0)
            torch.testing.assert_close(physical.long(), expected_slots, atol=0, rtol=0)
            query_width = 4 if step == 0 else 1
            expected_rows = torch.arange(self.history.numel(), device=requests.device, dtype=requests.dtype)
            torch.testing.assert_close(requests, expected_rows.repeat_interleave(query_width), atol=0, rtol=0)
            measured_indices.append(dict(
                round=len(frames) - before["frame"], step=step, prefixes=self.history.tolist(),
                shape=list(logical.shape), logical_sha256=sha256(logical.cpu().numpy().tobytes()).hexdigest(),
                physical_sha256=sha256(physical.cpu().numpy().tobytes()).hexdigest(),
            ))
        return logical, physical, requests

    def step(engine):
        result = old_step(engine)
        frames.append({r.request_id: list(r.outputs[0].token_ids)
                       for r in result if r.outputs and r.outputs[0].token_ids})
        return result

    def begin(*pos, **kw):
        if sys._getframe(1).f_globals.get("__name__") == "measure":
            before.update(frame=len(frames), target=mla())
        return old_reset(*pos, **kw)

    try:
        measure.WARM = 16
        rift_vllm.install_target_guided = install_target_guided
        FastTargetGuided.execute = eager
        DraftBuffers.indices = audited_indices
        torch.cuda.reset_peak_memory_stats = begin
        LLMEngine.step = step
        measure.run(SimpleNamespace(base=args.base, out=args.out, model="kda", precision="lq",
                                    strategy="F", length=4096, batch=2, repeat=0, diagnostic=False))
    finally:
        measure.WARM = old_warm
        rift_vllm.install_target_guided = old_install
        FastTargetGuided.execute = old_execute
        DraftBuffers.indices = old_indices
        torch.cuda.reset_peak_memory_stats = old_reset
        LLMEngine.step = old_step

    timed = frames[before["frame"]:]
    assert len(timed) == 64 and all(len(frame) == 2 for frame in timed)
    assert Counter((row["round"], row["step"]) for row in measured_indices) == {
        (r, s): 1 for r in range(64) for s in range(3)
    }
    replay = dict(warm_frames=frames[:before["frame"]], timed_frames=timed,
                  accepted_per_round=[{key: len(tokens) - 1 for key, tokens in frame.items()}
                                      for frame in timed])
    target = dict(before=before["target"], after=mla())
    assert target["after"]["rounds"] - target["before"]["rounds"] == 64
    assert target["after"]["query_shapes"] == [8]
    measure.save(args.out / "target_mla_graph.json", target)
    measure.save(args.out / "model_replay.json", replay)
    measure.save(args.out / "index_audit.json", measured_indices)
    measure.save(args.out / "diagnostic_manifest.json", dict(
        scope="grouped_eager_only_draft", wall_time_includes_index_audit=True,
        source={name: digest(HERE / name) for name in (*SOURCE, Path(__file__).name)}))
    manifest = read(args.out / "manifest.json")
    timing = read(args.out / "timing.json")
    return manifest, timing, replay


def first_diff(left, right):
    return next((i for i, (a, b) in enumerate(zip(left, right)) if a != b),
                None if len(left) == len(right) else min(len(left), len(right)))


def flat_comparison(left, right):
    def flatten(replay):
        output = {}
        for frame in replay["warm_frames"] + replay["timed_frames"]:
            for request, tokens in frame.items():
                output.setdefault(request, []).extend(tokens)
        return output

    a, b = flatten(left), flatten(right)
    assert a.keys() == b.keys()
    return {request: dict(left_tokens=len(a[request]), right_tokens=len(b[request]),
                          compared=min(len(a[request]), len(b[request])),
                          first_differing_token=next((i for i, (x, y) in enumerate(zip(a[request], b[request]))
                                                       if x != y), None))
            for request in a}


def selection(timing):
    first, last = (timing[key] for key in ("selection_before", "selection_after"))
    return dict(refreshes=last["refreshes"] - first["refreshes"], last_refresh=last["last_refresh"],
                stage_reads=[b - a for a, b in zip(first["decode_reads"], last["decode_reads"])],
                full_budget_reads=[b - a for a, b in zip(first["history_budget_reads"], last["history_budget_reads"])],
                last_read=last["last_read"])


def binding(path, files):
    return dict(path=str(path), sha256={name: digest(path / name) for name in files})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path(measure.DEFAULT_BASE))
    parser.add_argument("--old-receipt", type=Path, required=True)
    parser.add_argument("--graph-receipt", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("--out must be a new or empty diagnostic directory")

    old_manifest, old_timing, old = load_reference(args.old_receipt, "old_f")
    graph_manifest, graph_timing, graph = load_reference(args.graph_receipt, "fast_f")
    assert same_inputs(old_manifest, graph_manifest)
    manifest, timing, eager = record_run(args)
    assert same_inputs(graph_manifest, manifest)
    assert all(manifest["adaptation_sha256"][name] == graph_manifest["adaptation_sha256"][name]
               for name in ("measure.py", "kda_mla_graph.py", "ling_kda.py", "gdn_verify.py",
                            "rift_vllm.py", "rift_indices.py", "rift_indexed_attention.py"))
    assert timing["graph_replays_per_round"] == [1] * 64
    assert timing["active_rows"] == [[2, 8, 64]] and timing["preemptions"] == 0
    a, b = (timing[k]["draft_graph"] for k in ("selection_before", "selection_after"))
    assert a["captures"] == b["captures"] == a["replays"] == b["replays"] == [0, 0, 0]
    assert [y - x for x, y in zip(a["indexed_forwards"], b["indexed_forwards"])] == [64, 64, 64]
    assert b["probability_residual"]

    graph_differences = {key: first_diff(graph[key], eager[key]) for key in graph}
    old_differences = {key: first_diff(old[key], eager[key]) for key in old}
    old_aligned = flat_comparison(old, eager)
    old_round = old_differences["accepted_per_round"]
    matching_selection = selection(graph_timing) == selection(timing)
    graph_equal = all(n is None for n in graph_differences.values()) and matching_selection
    old_prefix_exact = all(row["first_differing_token"] is None for row in old_aligned.values())
    old_full_exact = old_prefix_exact and all(row["left_tokens"] == row["right_tokens"]
                                               for row in old_aligned.values())
    summary = dict(
        model="kda", context=4096, batch=2, rounds=64, warm_min=16,
        qualified=graph_equal and old_prefix_exact,
        comparison=dict(graph_vs_eager_first_differences=graph_differences,
                        graph_vs_eager_flat=flat_comparison(graph, eager),
                        graph_vs_eager_selection_receipts_identical=matching_selection,
                        eager_verified_actual_fused_indices=192,
                        old_vs_eager_first_differences=old_differences, old_vs_eager_flat=old_aligned,
                        old_vs_eager_common_prefix_exact=old_prefix_exact,
                        old_vs_eager_full_output_exact=old_full_exact,
                        old_vs_eager_first_acceptance=None if old_round is None else dict(
                            round_zero_based=old_round, old=old["timed_frames"][old_round],
                            eager=eager["timed_frames"][old_round]),
                        old_vs_eager_selection_receipts_identical=selection(old_timing) == selection(timing)),
        originals=dict(graph=binding(args.graph_receipt, (*RAW, "exit.json")),
                       old=binding(args.old_receipt, (*RAW, "exit.json")),
                       eager=binding(args.out, (*RAW, "index_audit.json", "diagnostic_manifest.json"))),
    )
    measure.save(args.out / "comparison.json", summary)
    if not summary["qualified"]:
        raise RuntimeError("Draft graph or aligned target output disagrees; inspect comparison.json")


if __name__ == "__main__":
    main()
