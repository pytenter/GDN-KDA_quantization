"""Check exact raw target logits and acceptance on real Qwen GDN B requests."""

import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace


HERE = Path(__file__).resolve().parent
BASE = Path(os.environ.get("PRO6000_ASSETS", "/srv/pro6000-assets"))
BATCH, WIDTH, STEPS = 2, 4, 16
FLAG = "PRO6000_GDN_SHARED_VERIFY"
RECEIPTS = ("manifest.json", "timing.json", "model_replay.json",
            "target_verifier.json", "full_history.json", "raw_target_logits.json")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def run_case(args):
    os.environ.update(
        VLLM_USE_V2_MODEL_RUNNER="0", VLLM_ENABLE_V1_MULTIPROCESSING="0",
        VLLM_PLUGINS="", VLLM_WORKER_MULTIPROC_METHOD="spawn",
        FLASHINFER_CUDA_ARCH_LIST="12.0a", VLLM_USE_FLASHINFER_SAMPLER="0",
        HF_HUB_OFFLINE="1", VLLM_GDN_DECODE_KERNEL="triton",
    )
    os.environ[FLAG] = "1" if args.implementation == "shared" else "0"
    sys.path.insert(1, str(HERE.parent / "pro6000_vllm_gdn_six"))
    import six_case
    import torch
    from vllm.v1.engine.llm_engine import LLMEngine
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner

    measure = six_case.measure
    step, sample = LLMEngine.step, GPUModelRunner._sample
    original_steps = measure.STEPS
    seen = {}
    frame = -1

    def count_frame(engine, *pos, **kwargs):
        nonlocal frame
        frame += 1
        return step(engine, *pos, **kwargs)

    def observe(runner, logits, spec_decode_metadata):
        if spec_decode_metadata is not None:
            assert frame >= 0 and frame not in seen
            assert logits.ndim == 2 and logits.is_cuda
            assert not torch.cuda.is_current_stream_capturing()
            draft_counts = list(spec_decode_metadata.num_draft_tokens)
            draft_ids = spec_decode_metadata.draft_token_ids.tolist()
            req_ids = list(runner.input_batch.req_ids)
            assert len(draft_counts) == len(req_ids) and len(draft_ids) == sum(draft_counts)
            assert logits.shape[0] == len(req_ids) + len(draft_ids)
            # Compare raw vocabulary rows before rejection sampling can alter
            # logits in-place. The exported hashes cover even rejected choices.
            cpu = logits.detach().cpu().contiguous()
            assert bool(torch.isfinite(cpu).all())
            top = cpu.argmax(dim=-1).tolist()
            byte_rows = cpu.view(torch.uint8).numpy()
            rows, draft_offset, logit_offset = {}, 0, 0
            for req, count in zip(req_ids, draft_counts):
                stop = logit_offset + count + 1
                rows[req] = dict(
                    draft_ids=draft_ids[draft_offset:draft_offset + count],
                    top1=top[logit_offset:stop],
                    logit_sha256=[sha256(data).hexdigest() for data in byte_rows[logit_offset:stop]],
                )
                draft_offset += count
                logit_offset = stop
            seen[frame] = dict(frame=frame, dtype=str(cpu.dtype), vocabulary=cpu.shape[-1],
                               request_order=req_ids, requests=rows)
        return sample(runner, logits, spec_decode_metadata)

    measure.STEPS = STEPS
    LLMEngine.step = count_frame
    GPUModelRunner._sample = observe
    try:
        six_case.run(SimpleNamespace(precision="lq", strategy="B", batch=BATCH,
                                     repeat=0, check=True, base=args.base, out=args.out))
    finally:
        GPUModelRunner._sample = sample
        LLMEngine.step = step
        measure.STEPS = original_steps

    replay = read(args.out / "model_replay.json")
    first = len(replay["warm_frames"])
    assert frame + 1 == first + STEPS
    timed = [seen[index] for index in range(first, first + STEPS)]
    import gdn_verify

    measure.save(args.out / "raw_target_logits.json", dict(
        implementation=args.implementation, shared_flag=os.environ[FLAG],
        source_sha256=digest(Path(__file__)), verifier_sha256=digest(Path(gdn_verify.__file__)),
        description="Hash every raw target logits row before the vLLM rejection sampler",
        frames=timed))


def load(folder, implementation):
    manifest = read(folder / "manifest.json")
    timing = read(folder / "timing.json")
    replay = read(folder / "model_replay.json")
    site = read(folder / "target_verifier.json")
    draft = read(folder / "full_history.json")
    logits = read(folder / "raw_target_logits.json")
    assert logits["implementation"] == implementation
    assert logits["shared_flag"] == {"old": "0", "shared": "1"}[implementation]
    assert (manifest["model"], manifest["strategy"], manifest["precision"], manifest["context"],
            manifest["batch"], manifest["width"], manifest["steps"]) == (
                "gdn", "B", "lq", 32768, BATCH, WIDTH, STEPS)
    assert timing["graph_replays_per_round"] == [1] * STEPS and timing["preemptions"] == 0
    assert timing["active_rows"] == [[BATCH, BATCH * WIDTH, STEPS]]
    before, after = (site[name] for name in ("before", "after"))
    assert before["splits"] == after["splits"] == 16 and len(before["layers"]) == 8
    assert before["layers"].keys() == after["layers"].keys()
    for layer, record in after["layers"].items():
        assert record["full_batch_rounds"] - before["layers"][layer]["full_batch_rounds"] == STEPS
        assert min(record["last_sequence_lengths"]) >= manifest["context"]
    assert all(draft["after"]["calls"][str(index)] - draft["before"]["calls"][str(index)] == STEPS
               for index in range(WIDTH - 1))

    assert len(logits["frames"]) == len(replay["timed_frames"]) == STEPS
    assert len(replay["accepted_per_round"]) == STEPS
    rows = Counter()
    for index, (frame, committed, accept) in enumerate(zip(
            logits["frames"], replay["timed_frames"], replay["accepted_per_round"])):
        assert frame["frame"] == len(replay["warm_frames"]) + index
        # vLLM attaches an eight-hex-digit internal suffix at request admission.
        # Tie every logits row to the same archived prompt ID across processes.
        names = {}
        for request in frame["requests"]:
            if request in manifest["inputs"]:
                names[request] = request
            else:
                original, suffix = request.rsplit("-", 1)
                assert original in manifest["inputs"] and len(suffix) == 8
                int(suffix, 16)
                names[request] = original
        assert len(set(names.values())) == len(names) == BATCH
        frame["requests"] = {names[req]: value for req, value in frame["requests"].items()}
        frame["request_order"] = [names[req] for req in frame["request_order"]]
        assert set(frame["requests"]) == set(committed) == set(accept) == set(manifest["inputs"])
        assert sum(map(len, committed.values())) == timing["per_round"][index]
        for req, record in frame["requests"].items():
            count = accept[req]
            assert 0 <= count < WIDTH and len(committed[req]) == count + 1
            assert len(record["draft_ids"]) == WIDTH - 1
            assert len(record["top1"]) == len(record["logit_sha256"]) == WIDTH
            assert committed[req][:count] == record["draft_ids"][:count]
            rows["verification_logit_rows"] += WIDTH
            rows["all_drafts_accepted" if count == WIDTH - 1 else "rounds_with_rejected_drafts"] += 1
            if count < WIDTH - 1 and index + 1 < STEPS:
                rows["verified_followups_after_rejection"] += 1
    assert rows["verified_followups_after_rejection"] > 0
    return dict(manifest=manifest, timing=timing, replay=replay, logits=logits, counts=dict(rows),
                sha256={name: digest(folder / name) for name in RECEIPTS})


def compare(args):
    old = load(args.old, "old")
    new = load(args.shared, "shared")
    for key in ("model", "strategy", "precision", "context", "batch", "width", "steps", "uuid",
                "gpu", "vllm", "tilelang", "torch", "cuda", "config", "inputs", "frozen_book_sha256",
                "author_source_sha256", "model_files", "draft_files", "target_verifier_benchmark"):
        assert old["manifest"][key] == new["manifest"][key], key
    assert old["logits"]["description"] == new["logits"]["description"]
    first_logit_difference = next(
        (i for i, (before, after) in enumerate(zip(old["logits"]["frames"], new["logits"]["frames"]))
         if before != after), None)
    errors = {}
    if first_logit_difference is not None:
        errors["first_different_verify_frame"] = first_logit_difference
    for key in ("warm_frames", "timed_frames", "accepted_per_round"):
        if old["replay"][key] != new["replay"][key]:
            errors[key] = "different"
    if old["timing"]["outputs"] != new["timing"]["outputs"]:
        errors["timed_output_ranges_or_hashes"] = "different"
    result = dict(
        passed=not errors, failed_checks=errors, requests=BATCH, verified_rounds=STEPS,
        context_tokens=32768, grouped_split_kv=16, cuda_graph=True,
        exact_raw_logits=first_logit_difference is None,
        raw_logits_max_abs_error=0.0 if first_logit_difference is None else None,
        exact_accepted_lengths="accepted_per_round" not in errors,
        exact_committed_tokens="warm_frames" not in errors and "timed_frames" not in errors,
        capture_source_sha256={mode: run["logits"]["source_sha256"]
                               for mode, run in (("old", old), ("shared", new))},
        rollback_followup_definition="For each rejection followed by another captured round, compare the next round's raw target logits and accepted prefix",
        old=dict(counts=old["counts"], receipt_sha256=old["sha256"]),
        shared=dict(counts=new["counts"], receipt_sha256=new["sha256"]),
    )
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(result), flush=True)
    return int(bool(errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("--implementation", choices=("old", "shared"), required=True)
    run.add_argument("--out", required=True, type=Path)
    run.add_argument("--base", default=BASE, type=Path)
    match = commands.add_parser("compare")
    match.add_argument("--old", required=True, type=Path)
    match.add_argument("--shared", required=True, type=Path)
    match.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "run":
        return run_case(args)
    return compare(args)


if __name__ == "__main__":
    raise SystemExit(main())
