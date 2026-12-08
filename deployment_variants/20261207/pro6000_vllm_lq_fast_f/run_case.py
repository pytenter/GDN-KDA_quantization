"""Apply one draft path to the original fixed-round PRO 6000 runner."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace


HERE = Path(__file__).resolve().parent
BASELINE = HERE.parent / "pro6000_vllm_lq"
sys.path.insert(1, str(BASELINE))

import measure


VARIANTS = ("full_b", "old_f", "fast_f")


def read(path):
    return json.loads(path.read_bytes())


def run(args):
    os.environ.update(VLLM_USE_V2_MODEL_RUNNER="0", VLLM_ENABLE_V1_MULTIPROCESSING="0",
                      VLLM_PLUGINS="", VLLM_WORKER_MULTIPROC_METHOD="spawn",
                      FLASHINFER_CUDA_ARCH_LIST="12.0a", VLLM_USE_FLASHINFER_SAMPLER="0",
                      HF_HUB_OFFLINE="1", VLLM_GDN_DECODE_KERNEL="triton")
    import torch
    from vllm.v1.engine.llm_engine import LLMEngine

    strategy = "B" if args.variant == "full_b" else "F"
    mla = None
    if args.model == "kda":
        from kda_mla_graph import install_causal_mla_graph

        mla = install_causal_mla_graph()
    full_history = None
    if args.variant == "full_b" and args.check:
        from vllm_draft_receipt import install_full_history_probe

        full_history = install_full_history_probe()
    rift_install = None
    if args.variant == "fast_f":
        import rift_vllm
        from fast_rift import install_target_guided

        rift_install = rift_vllm.install_target_guided
        rift_vllm.install_target_guided = install_target_guided

    before = {}
    frames = []
    original_step = LLMEngine.step
    original_reset = torch.cuda.reset_peak_memory_stats
    original_save = measure.save

    def capture_commits(engine):
        result = original_step(engine)
        frames.append({r.request_id: list(r.outputs[0].token_ids)
                       for r in result if r.outputs and r.outputs[0].token_ids})
        return result

    def on_timing_start(*pos, **kw):
        if sys._getframe(1).f_globals.get("__name__") == "measure":
            before["frame"] = len(frames)
            if mla is not None:
                before["target_mla"] = mla()
            if full_history is not None:
                before["full_history"] = full_history()
        return original_reset(*pos, **kw)

    def save(path, value):
        if path == args.out / "manifest.json":
            value = dict(value, followup=dict(variant=args.variant, qualification=args.check,
                         files={p.name: sha256(p.read_bytes()).hexdigest()
                                for p in sorted(HERE.glob("*.py"))}))
        original_save(path, value)

    if args.check:
        LLMEngine.step = capture_commits
    # Leave enough fully packed warmup rounds to capture all three drafter graphs.
    original_warm = measure.WARM
    measure.WARM = 16
    torch.cuda.reset_peak_memory_stats = on_timing_start
    measure.save = save
    try:
        measure.run(SimpleNamespace(base=args.base, out=args.out, model=args.model,
                                    precision="lq", strategy=strategy, length=args.length,
                                    batch=args.batch, repeat=args.repeat, diagnostic=False))
    finally:
        LLMEngine.step = original_step
        torch.cuda.reset_peak_memory_stats = original_reset
        measure.save = original_save
        measure.WARM = original_warm
        if rift_install is not None:
            rift_vllm.install_target_guided = rift_install

    timing = read(args.out / "timing.json")
    graph_replays = timing["graph_replays_per_round"]
    expected = 4 if args.variant == "fast_f" else 1
    if graph_replays != [expected] * measure.STEPS:
        raise RuntimeError(f"Expected {expected} graph replays each timed round, got {graph_replays}")
    if args.variant == "fast_f":
        first, last = (timing[key]["draft_graph"] for key in ("selection_before", "selection_after"))
        assert first["captures"] == last["captures"] == [1, 1, 1]
        for key in ("replays", "indexed_forwards"):
            assert [final - start for start, final in zip(first[key], last[key])] == [measure.STEPS] * 3
    if mla is not None:
        after = mla()
        assert after["rounds"] - before["target_mla"]["rounds"] == measure.STEPS
        assert args.batch * 4 in after["query_shapes"] and ".layers.23." in after["target_layer"]
        prefixes = after["first_request_prefixes"]
        assert len(prefixes) == 4 and prefixes == list(range(prefixes[0], prefixes[0] + 4))
        original_save(args.out / "target_mla_graph.json", dict(before=before["target_mla"], after=after))
    if full_history is not None:
        after = full_history()
        for index in range(3):
            assert after["calls"][index] - before["full_history"]["calls"][index] == measure.STEPS
            visible = after["latest_by_step"][index]["sampled_visible_lengths"]
            assert len(visible) == args.batch and min(visible) >= args.length
        original_save(args.out / "full_history.json", dict(before=before["full_history"], after=after))
    if args.check:
        timed = frames[before["frame"]:]
        assert len(timed) == measure.STEPS and all(len(f) == args.batch for f in timed)
        assert all(sum(map(len, f.values())) == n for f, n in zip(timed, timing["per_round"]))
        original_save(args.out / "model_replay.json", dict(warm_frames=frames[:before["frame"]],
                      timed_frames=timed, accepted_per_round=[{k: len(v) - 1 for k, v in f.items()}
                                                            for f in timed]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", required=True, choices=VARIANTS)
    parser.add_argument("--model", required=True, choices=("gdn", "kda"))
    parser.add_argument("--base", type=Path, default=Path(measure.DEFAULT_BASE))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--length", required=True, type=int, choices=(4096, 8192))
    parser.add_argument("--batch", required=True, type=int, choices=(1, 2, 32))
    parser.add_argument("--repeat", required=True, type=int)
    parser.add_argument("--check", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
