"""Time one exact 4K or 8K GDN batch-64 case using the frozen vLLM runner."""

import argparse
from collections import Counter
from functools import wraps
from hashlib import sha256
import os
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
BATCH = 64
WARM = 16
STEPS = 64

sys.path.insert(1, str(HERE.parent))
from pro6000_gdn_f_capacity import case as capacity


def probe_full_draft_history():
    """Reuse the native MTP metadata probe during warmup only."""
    from vllm.v1.engine.llm_engine import LLMEngine
    from vllm.v1.spec_decode.llm_base_proposer import SpecDecodeBaseProposer
    from vllm_draft_receipt import install_full_history_probe

    build = SpecDecodeBaseProposer.build_per_group_and_layer_attn_metadata
    propose = SpecDecodeBaseProposer.propose
    receipt = install_full_history_probe()
    step = LLMEngine.step
    counts = Counter()
    measured = {}

    def restore():
        SpecDecodeBaseProposer.build_per_group_and_layer_attn_metadata = build
        SpecDecodeBaseProposer.propose = propose
        LLMEngine.step = step

    @wraps(step)
    def observe(engine, *args, **kwargs):
        responses = step(engine, *args, **kwargs)
        for response in responses:
            if response.outputs:
                counts[response.request_id] += len(response.outputs[0].token_ids)
        # measure.run starts its clock only after all requests finish warming.
        if len(counts) == BATCH and min(counts.values()) >= WARM:
            measured.update(receipt())
            restore()
        return responses

    LLMEngine.step = observe
    return measured, restore


def run(args):
    spec = args.strategy != "A"
    os.environ.update(VLLM_USE_V2_MODEL_RUNNER="0", VLLM_ENABLE_V1_MULTIPROCESSING="0",
                      VLLM_PLUGINS="", FLASHINFER_CUDA_ARCH_LIST="12.0a",
                      VLLM_USE_FLASHINFER_SAMPLER="0", HF_HUB_OFFLINE="1",
                      VLLM_GDN_DECODE_KERNEL="triton",
                      PRO6000_GDN_SHARED_VERIFY="1" if spec and args.precision == "lq" else "0",
                      PRO6000_GDN_FUSED_VERIFY="0")
    sys.path.insert(1, str(HERE.parent / "pro6000_vllm_gdn_six"))
    import six_case
    import torch

    # measure.run checks the physical GPU UUID, SM120, vLLM and TileLang.
    length, input_loader = six_case.long_case.LENGTH, six_case.long_case.load_inputs
    six_case.long_case.LENGTH, six_case.long_case.load_inputs = args.length, capacity.load_inputs
    original_install = six_case.measure.install_lq
    if spec and args.precision == "lq":
        collect, bind = capacity.observe_precision("lq", BATCH, six_case, torch)
    else:
        collect, bind = six_case.precision_probe(args.precision, args.strategy)

    @wraps(original_install)
    def install(*pos, **kwargs):
        result = original_install(*pos, **kwargs)
        bind()
        return result

    if bind is not None:
        six_case.measure.install_lq = install
    if args.strategy == "B":
        draft, restore = probe_full_draft_history()
    assert six_case.measure.STEPS == STEPS
    args.batch, args.check = BATCH, False
    try:
        six_case.run(args)
    finally:
        if args.strategy == "B":
            restore()
        six_case.measure.install_lq = original_install
        six_case.long_case.LENGTH, six_case.long_case.load_inputs = length, input_loader

    precision = collect()
    if args.precision == "fp":
        shape = [BATCH, 4] if spec else None
        assert all(v["candidate_slots"] == shape for v in precision["layers"].values())
    path = args.out / "manifest.json"
    manifest = capacity.read(path)
    assert manifest["context"] == args.length and manifest["batch"] == BATCH
    assert manifest["steps"] == STEPS and manifest["warm_min"] == WARM
    assert manifest["strategy"] == args.strategy and manifest["precision"] == args.precision
    assert len({v["source_id"] for v in manifest["inputs"].values()}) == BATCH
    if args.strategy == "B":
        snapshots = draft.get("latest_by_step", {})
        assert set(snapshots) == {0, 1, 2}, "Native MTP history warmup never reached all draft stages"
        for phase, sample in snapshots.items():
            visible = sample["sampled_visible_lengths"]
            assert len(visible) == BATCH and min(visible) >= args.length
            assert sample["layers"] == ["mtp.layers.0.self_attn.attn"]
        six_case.measure.save(args.out / "draft_history_warmup.json", draft)
    manifest["batch64"] = dict(
        source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        input_loader_sha256=sha256(Path(capacity.__file__).read_bytes()).hexdigest(),
        recurrent_path=precision["implementation"],
        grouped_target_verification=spec,
        draft_history="full" if args.strategy == "B" else "target_guided_2048" if spec else None,
    )
    six_case.measure.save(path, manifest)
    six_case.measure.save(args.out / "precision_probe.json", precision)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--length", type=int, choices=capacity.LENGTHS, required=True)
    parser.add_argument("--precision", choices=("fp", "lq"), required=True)
    parser.add_argument("--strategy", choices=("A", "B", "F"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeat", type=int, choices=(1, 2, 3), required=True)
    parser.add_argument("--base", type=Path, default=capacity.BASE)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
