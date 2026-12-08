"""Trace greedy NEXTN acceptance on archived, teacher-forced GDN prefixes."""

import argparse
from array import array
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace


HERE = Path(__file__).resolve().parent
BASE = Path(os.environ.get("PRO6000_ASSETS", "/srv/pro6000-assets"))
sys.path.insert(1, str(HERE.parent / "pro6000_vllm_gdn_six"))
import six_case


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def opposite(precision):
    return {"fp": "lq", "lq": "fp"}[precision]


def configure(precision):
    os.environ.update(VLLM_USE_V2_MODEL_RUNNER="0", VLLM_ENABLE_V1_MULTIPROCESSING="0",
                      VLLM_PLUGINS="", VLLM_WORKER_MULTIPROC_METHOD="spawn",
                      FLASHINFER_CUDA_ARCH_LIST="12.0a", VLLM_USE_FLASHINFER_SAMPLER="0",
                      HF_HUB_OFFLINE="1", VLLM_GDN_DECODE_KERNEL="triton",
                      PRO6000_GDN_SHARED_VERIFY=str(int(precision == "lq")),
                      PRO6000_GDN_FUSED_VERIFY="0")


def run_engine(args):
    original_steps = six_case.measure.STEPS
    six_case.measure.STEPS = args.steps
    try:
        six_case.run(SimpleNamespace(precision=args.target, strategy="B",
                                     batch=args.batch, repeat=0, check=True,
                                     base=args.base, out=args.out))
    finally:
        six_case.measure.STEPS = original_steps


def generate(args):
    configure(args.target)
    run_engine(args)
    trace = read(args.out / "model_replay.json")
    manifest = read(args.out / "manifest.json")
    generated = {case: [] for case in manifest["inputs"]}
    for frame in trace["warm_frames"] + trace["timed_frames"]:
        for case, tokens in frame.items():
            generated[case].extend(tokens)
    assert min(map(len, generated.values())) >= args.steps + 16
    write(args.out / "reference.json", dict(precision=args.target, inputs=manifest["inputs"],
          frozen_book_sha256=manifest["frozen_book_sha256"], generated=generated,
          realization_sha256=sha256((args.out/"model_replay.json").read_bytes()).hexdigest()))


def matches(proposed, target):
    count = 0
    for candidate, expected in zip(proposed, target):
        if candidate != expected:
            break
        count += 1
    return count


class Trace:
    def __init__(self, args):
        self.args = args
        prompts, inputs, book = six_case.long_case.load_inputs(args.base, "gdn", 32768, args.batch)
        reference = read(args.reference)
        assert reference["precision"] == "fp" and reference["inputs"] == inputs
        assert list(reference["inputs"]) == list(inputs) and reference["frozen_book_sha256"] == book
        self.reference = reference["generated"]
        self.digest = {case: sha256(tokens.tobytes()) for case, tokens in prompts.items()}
        self.committed = {case: 0 for case in prompts}
        self.inputs = inputs
        self.rows = []
        self.foreign = {}
        self.missing_foreign = []
        self.request_lookup = {}
        self.scheduled = {}
        if args.draft_tape:
            for line in args.draft_tape.read_text().splitlines():
                row = json.loads(line)
                case = row["request_id"]
                assert row["target"] == row["draft"] == opposite(args.target)
                assert row["generated_tokens"] >= 0 and case in inputs
                key = case, row["generated_tokens"]
                assert key not in self.foreign
                self.foreign[key] = row

    def canonical(self, request):
        if request not in self.request_lookup:
            if request in self.inputs:
                case = request
            else:
                case, suffix = request.rsplit("-", 1)
                assert case in self.inputs and len(suffix) == 8
                int(suffix, 16)
            self.request_lookup[request] = case
        return self.request_lookup[request]

    def choose_drafts(self, scheduler, output):
        from vllm.v1.outputs import DraftTokenIds

        selected = []
        for request_id, native in zip(output.req_ids, output.draft_token_ids, strict=True):
            req = scheduler.requests.get(request_id)
            choice = native
            if req is not None and not req.is_finished() and not req.is_prefill_chunk and len(native) == 3:
                case = self.canonical(request_id)
                count = req.num_output_tokens
                if self.args.draft_tape:
                    source = self.foreign.get((case, count))
                    if source is None:
                        self.missing_foreign.append((case, count))
                    else:
                        choice = source["proposed"]
                self.scheduled[case, count] = list(choice)
            selected.append(choice)
        return DraftTokenIds(req_ids=output.req_ids, draft_token_ids=selected)

    def observe_sample(self, runner, logits, meta, natural):
        import torch

        batch = runner.input_batch
        requests = [self.canonical(req) for req in batch.req_ids]
        live = ~runner.discard_request_mask.np[:len(requests)]
        counts = [int(n) for n in meta.num_draft_tokens] if meta is not None else [0] * len(requests)
        if meta is not None:
            draft = meta.draft_token_ids.tolist()
            target_indices = meta.target_logits_indices.tolist()
            bonus_indices = meta.bonus_logits_indices.tolist()
            assert sum(counts) == len(draft) == len(target_indices)
            assert len(bonus_indices) == len(requests)
            tops = logits.argmax(dim=-1)
            scores = logits.topk(2, dim=-1).values.float()
            # The raw verifier rows are gathered by its own index metadata.
            proposed_rows = torch.tensor(draft, dtype=torch.int64, device=logits.device)
            draft_scores = logits.index_select(0, meta.target_logits_indices).gather(
                1, proposed_rows[:, None]).flatten().float()
            scores_cpu, tops_cpu, draft_cpu = scores.tolist(), tops.tolist(), draft_scores.tolist()
            actual = natural.sampled_token_ids.tolist()
            offset = 0
            for row, (case, count) in enumerate(zip(requests, counts, strict=True)):
                right = offset + count
                p = self.committed[case]
                if live[row] and count == 3:
                    proposal = draft[offset:right]
                    assert proposal == self.scheduled[case, p], (case, p, proposal)
                    indices = target_indices[offset:right] + [bonus_indices[row]]
                    target_top1 = [tops_cpu[i] for i in indices]
                    accepted = sum(token != -1 for token in actual[row]) - 1
                    assert accepted == matches(proposal, target_top1), (case, p, proposal, target_top1, actual[row])
                    foreign = self.foreign.get((case, p))
                    if foreign is not None:
                        assert self.digest[case].hexdigest() == foreign["prefix_sha256"]
                    if not self.args.draft_tape or foreign is not None:
                        self.rows.append(dict(
                            request_id=case, prefix_tokens=32768+p, generated_tokens=p,
                            prefix_sha256=self.digest[case].hexdigest(), target=self.args.target,
                            draft=opposite(self.args.target) if foreign is not None else self.args.target,
                            proposed=proposal, target_top1=target_top1, accepted=accepted,
                            target_top1_margin=[scores_cpu[i][0]-scores_cpu[i][1] for i in indices],
                            target_minus_proposed=[scores_cpu[idx][0]-draft_cpu[j]
                                                  for idx, j in zip(indices[:3], range(offset,right), strict=True)]))
                offset = right

        forced = [[-1] * natural.sampled_token_ids.shape[1] for _ in requests]
        for row, (case, is_live) in enumerate(zip(requests, live, strict=True)):
            if is_live:
                p = self.committed[case]
                if p >= len(self.reference[case]):
                    raise RuntimeError(f"Frozen continuation ended at {case}, token {p}")
                forced[row][0] = self.reference[case][p]
        natural.sampled_token_ids = torch.tensor(forced, dtype=natural.sampled_token_ids.dtype,
                                                  device=natural.sampled_token_ids.device)
        return natural

    def observe_commits(self, outputs):
        for output in outputs:
            case = self.canonical(output.request_id)
            ids = list(output.outputs[0].token_ids)
            if ids:
                p = self.committed[case]
                assert ids == [self.reference[case][p]], (case, p, ids)
                self.digest[case].update(array("I", ids).tobytes())
                self.committed[case] += 1
        return outputs


def replay(args):
    configure(args.target)
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.engine.llm_engine import LLMEngine
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner

    trace = Trace(args)
    original_sample = GPUModelRunner._sample
    original_step = LLMEngine.step
    original_draft = Scheduler.update_draft_token_ids

    def schedule_draft(scheduler, output):
        return original_draft(scheduler, trace.choose_drafts(scheduler, output))

    def sample(runner, logits, meta):
        recorded_logits = logits.clone() if meta is not None else logits
        original = original_sample(runner, logits, meta)
        return trace.observe_sample(runner, recorded_logits, meta, original)

    def step(engine, *pos, **kwargs):
        return trace.observe_commits(original_step(engine, *pos, **kwargs))

    Scheduler.update_draft_token_ids = schedule_draft
    GPUModelRunner._sample = sample
    LLMEngine.step = step
    try:
        run_engine(args)
    finally:
        Scheduler.update_draft_token_ids = original_draft
        GPUModelRunner._sample = original_sample
        LLMEngine.step = original_step

    timing = read(args.out / "timing.json")
    assert timing["graph_replays_per_round"] == [1] * args.steps
    assert timing["preemptions"] == 0
    assert timing["per_round"] == [args.batch] * args.steps
    coverage = {case: sum(row["request_id"] == case for row in trace.rows) for case in trace.inputs}
    assert min(coverage.values()) >= args.steps - 1, coverage
    with (args.out / "acceptance.jsonl").open("x") as stream:
        for row in trace.rows:
            stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
    write(args.out / "replay-proof.json", dict(
        target=args.target, draft=opposite(args.target) if args.draft_tape else args.target,
        forced_one_commit=True, coverage=coverage, forced_total_positions=trace.committed,
        discarded_foreign_missing=trace.missing_foreign,
        reference_sha256=sha256(args.reference.read_bytes()).hexdigest(),
        source_sha256=sha256(Path(__file__).read_bytes()).hexdigest()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("generate", "replay"))
    p.add_argument("--target", required=True, choices=("fp", "lq"))
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--base", type=Path, default=BASE)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--steps", type=int, default=64)
    p.add_argument("--reference", type=Path)
    p.add_argument("--draft-tape", type=Path)
    args = p.parse_args()
    assert (args.reference is not None) == (args.phase == "replay")
    (generate if args.phase == "generate" else replay)(args)


if __name__ == "__main__":
    main()
