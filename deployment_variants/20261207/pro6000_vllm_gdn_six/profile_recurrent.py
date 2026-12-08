"""Time the deployed Qwen GDN recurrence on synthetic post-convolution inputs."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys

import torch


ROOT = Path(__file__).resolve().parent.parent / "pro6000_vllm_lq"
sys.path.insert(0, str(ROOT))
AUTHOR = "cd137e74928ce7284aef087233a390360d3ff073"
BATCH, H, HV, D, WINDOW = 32, 16, 32, 128, 16
ROUNDS = 16


def accepted_at(step):
    return [(row + step) % 4 + 1 for row in range(BATCH)]


def clock_reference(width):
    """Count attempted flushes, including those in a subsequently rejected candidate."""
    starts = [row % WINDOW for row in range(BATCH)]
    clocks = [[0] * width for _ in starts]
    for row, warm in enumerate(starts):
        clocks[row][accepted_at(0)[row] - 1 if width == 4 else 0] = warm
    by_position = [0] * width
    for step in range(ROUNDS):
        accepted = accepted_at(step)
        for row in range(BATCH):
            clock = clocks[row][accepted[row] - 1 if width == 4 else 0]
            for position in range(width):
                by_position[position] += int(clock == WINDOW - 1)
                clock = (clock + 1) % WINDOW
                clocks[row][position] = clock
    return clocks, by_position


class Fixture:
    def __init__(self, precision, width):
        from leapquant.state import LeapQuantState
        from vllm.third_party.flash_linear_attention.ops import (
            fused_recurrent_gated_delta_rule_packed_decode,
            fused_sigmoid_gating_delta_rule_update,
        )

        self.precision, self.width = precision, width
        self.device = torch.device("cuda")
        self.rng = torch.Generator(device=self.device).manual_seed(65007)
        self.native_ordinary = fused_recurrent_gated_delta_rule_packed_decode
        self.native_verify = fused_sigmoid_gating_delta_rule_update
        self.slots = torch.arange(1, 1 + BATCH * width, device=self.device,
                                  dtype=torch.int32).reshape(BATCH, width)
        self.starts = torch.arange(0, (BATCH + 1) * width, width, device=self.device,
                                   dtype=torch.int32)
        self.accepts = [torch.tensor(accepted_at(step), device=self.device, dtype=torch.int32)
                        for step in range(ROUNDS)]
        previous = self.accepts[0].tolist() if width == 4 else [1] * BATCH
        self.initial_slots = torch.tensor([row * width + count for row, count in enumerate(previous)],
                                          device=self.device, dtype=torch.int32)
        self.backing = torch.zeros((1 + BATCH * width, HV, D, D), device=self.device,
                                   dtype=torch.float32)
        self.a_log = -self.random(HV, dtype=torch.float32).abs()
        self.dt_bias = -2 + self.random(HV, dtype=torch.float32)
        self.backing.index_copy_(0, self.initial_slots.long(),
                                 self.random(BATCH, HV, D, D, dtype=torch.float32))
        self.author = LeapQuantState(self.backing, H=H, nmax=BATCH) if precision == "lq" else None
        if self.author is not None:
            self.author.quantize(self.backing, self.initial_slots)
        self.ordinary_out = torch.empty((BATCH, HV, D), device=self.device, dtype=torch.bfloat16)
        self.mixed, self.a, self.b = self.inputs(BATCH * width)
        self.q, self.k, self.v = (
            x.view(1, BATCH * width, heads, D)
            for x, heads in zip(self.mixed.split((H * D, H * D, HV * D), dim=-1), (H, H, HV))
        )

        # Pre-advance live snapshots with the actual ordinary kernels. Stagger
        # W16 counters across rows, as occurs after varying acceptance lengths.
        warm = self.inputs(BATCH)
        phases = torch.arange(BATCH, device=self.device) % WINDOW
        for step in range(WINDOW - 1):
            slots = torch.where(phases > step, self.initial_slots, 0)
            self.ordinary(*warm, slots)
        self.state_tensors = [self.backing]
        if self.author is not None:
            self.state_tensors.extend(getattr(self.author, name) for name in
                                      ("Kbuf", "Ubuf", "Wbuf", "Pbuf", "Gbuf", "hcnt"))
        self.snapshots = [tensor.clone() for tensor in self.state_tensors]

    def random(self, *shape, dtype=torch.bfloat16):
        return torch.randn(shape, device=self.device, dtype=dtype, generator=self.rng) * 0.1

    def inputs(self, tokens):
        return self.random(tokens, (H * 2 + HV) * D), self.random(tokens, HV), self.random(tokens, HV)

    def ordinary(self, mixed, a, b, slots):
        if self.author is None:
            self.native_ordinary(mixed_qkv=mixed, a=a, b=b, A_log=self.a_log, dt_bias=self.dt_bias,
                                 scale=D ** -0.5, initial_state=self.backing,
                                 out=self.ordinary_out.unsqueeze(1), ssm_state_indices=slots,
                                 use_qk_l2norm_in_kernel=True)
        else:
            self.author.decode(self.backing, mixed, a, b, self.a_log, self.dt_bias, slots,
                               self.ordinary_out)
        return self.ordinary_out

    def verify(self, previous):
        if self.author is None:
            result, _ = self.native_verify(
                A_log=self.a_log, a=self.a, b=self.b, dt_bias=self.dt_bias,
                q=self.q, k=self.k, v=self.v, initial_state=self.backing, inplace_final_state=True,
                cu_seqlens=self.starts, ssm_state_indices=self.slots, num_accepted_tokens=previous,
                use_qk_l2norm_in_kernel=True,
            )
            return result
        from gdn_verify import verify_chain

        # The deployed LQ hook receives separate Q/K/V, then packs them here.
        tokens = BATCH * self.width
        packed = torch.cat([x.reshape(tokens, -1) for x in (self.q, self.k, self.v)], dim=1)
        return verify_chain(self.author, self.backing, packed, self.a, self.b,
                            self.a_log, self.dt_bias, self.slots, self.starts, previous)

    def restore(self):
        for tensor, frozen in zip(self.state_tensors, self.snapshots):
            tensor.copy_(frozen)

    def capture(self):
        if self.width == 1:
            run = lambda step: self.ordinary(self.mixed, self.a, self.b, self.initial_slots)
        else:
            run = lambda step: self.verify(self.accepts[step])
        self.restore()
        run(0)
        torch.cuda.synchronize()
        self.restore()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            for step in range(ROUNDS):
                self.last_output = run(step)
        self.restore()
        self.graph.replay()
        torch.cuda.synchronize()
        assert torch.isfinite(self.last_output).all(), (self.precision, self.width)
        self.boundaries = None
        if self.author is not None:
            clocks, self.boundaries = clock_reference(self.width)
            expected = torch.tensor(clocks, dtype=torch.int32, device=self.device)
            assert torch.equal(self.author.hcnt[self.slots.long()], expected[..., None].expand(-1, -1, HV))
            assert all(n > 0 for n in self.boundaries), self.boundaries

    def elapsed(self, replays):
        self.restore()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(replays):
            self.graph.replay()
        end.record()
        end.synchronize()
        assert torch.isfinite(self.last_output).all(), (self.precision, self.width)
        return 1000 * start.elapsed_time(end) / (replays * ROUNDS)


def main():
    from importlib.metadata import version
    from qualify_gdn_verify import tune_sm120

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--replays", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    assert args.replays > 0 and args.repeats >= 3
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (12, 0)
    assert version("vllm") == "0.30.0" and version("tilelang") == "0.1.12"
    tune_sm120()
    results = {}
    for variant, width in (("A", 1), ("verify", 4)):
        fixtures = {precision: Fixture(precision, width) for precision in ("fp", "lq")}
        for fixture in fixtures.values():
            fixture.capture()
        measures = {"fp": [], "lq": []}
        for repeat in range(args.repeats):
            order = ("fp", "lq") if repeat % 2 == 0 else ("lq", "fp")
            for precision in order:
                measures[precision].append(fixtures[precision].elapsed(args.replays))
        speedups = [fp / lq for fp, lq in zip(measures["fp"], measures["lq"])]
        results[variant] = dict(
            candidate_positions=width, measured_us_per_round=measures,
            median_us_per_round={p: median(values) for p, values in measures.items()},
            per_repeat_lq_speedup=speedups, paired_median_lq_speedup=median(speedups),
            lq_boundary_requests_by_position_in_one_graph=fixtures["lq"].boundaries,
            lq_boundary_heads_by_position_in_one_graph=[HV * n for n in fixtures["lq"].boundaries],
        )
        del fixture, fixtures
        torch.cuda.empty_cache()
    props = torch.cuda.get_device_properties(0)
    payload = dict(
        scope="synthetic single-layer recurrence after convolution, attention and model weights excluded",
        cohort="both policies B and F use the same candidate recurrence",
        batch=BATCH, query_heads=H, value_heads=HV, state_k=D, state_v=D, lq_window=WINDOW, lq_rank=4,
        vllm=version("vllm"), tilelang=version("tilelang"), torch=torch.__version__, gpu=props.name,
        gpu_uuid=str(props.uuid), advertised_author_commit=AUTHOR,
        candidate_schedule="previous counts 1–4, rotating by request and round",
        graph_rounds=ROUNDS, cuda_event_replays_per_repeat=args.replays,
        source_sha256={p.name: sha256(p.read_bytes()).hexdigest() for p in
                       (Path(__file__), ROOT / "gdn_verify.py", ROOT / "qualify_gdn_verify.py")},
        results=results,
    )
    with args.out.open("x") as fd:
        json.dump(payload, fd, indent=2, allow_nan=False)
        fd.write("\n")


if __name__ == "__main__":
    main()
