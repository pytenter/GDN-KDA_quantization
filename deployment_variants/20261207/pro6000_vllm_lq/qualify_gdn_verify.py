"""Fixed tensor replay of vLLM slot selection against the author kernels.

This qualifies the packed recurrent state arithmetic and acceptance transaction.
It does not replace a model-level test of vLLM scheduling, logits or sampling.
"""

import argparse
import importlib.metadata
import json
from pathlib import Path

import torch
from leapquant import kernels
from leapquant.state import LeapQuantState

from gdn_verify import drain_trace, enable_trace, verify_chain


def tune_sm120():
    def bind(factory, tuning):
        def configured(*args, **kwargs):
            return factory(*args, **dict(kwargs, **tuning))
        return configured
    kernels.make_gdn_step = bind(
        kernels.make_gdn_step, dict(NSTAGE=2, NCG=1, NNW=2))
    kernels.make_kda_step = bind(
        kernels.make_kda_step, dict(NSTAGE=2, NSTAGEQ=2, NCG=1, NNW=2))
    kernels.make_flush = bind(kernels.make_flush, dict(NCG=1))


class AuthorReplay:
    heads = 16
    width = 128
    slots = 21

    def __init__(self, model):
        self.kda = model == "kda"
        self.model = "Ling-3.0-tiny" if self.kda else "Qwen3.5-9B"
        self.value_heads = 16 if self.kda else 32
        self.gate_width = self.width if self.kda else 1
        self.device = torch.device("cuda")
        self.rng = torch.Generator(device=self.device).manual_seed(65007)
        self.ssm = torch.zeros(
            self.slots, self.value_heads, self.width, self.width,
            dtype=torch.float32, device=self.device,
        )
        self.state = LeapQuantState(
            self.ssm, H=self.heads, nmax=3, kda=self.kda,
            gate_lower_bound=-5.0 if self.kda else 0.0,
        )
        self.a_log = -self.random(self.value_heads, dtype=torch.float32).abs()
        self.dt_bias = -2 + self.random(
            self.value_heads * self.gate_width, dtype=torch.float32)
        self.candidates = self.tensor([[1, 2, 3, 4], [5, 6, 7, 8], [0, 0, 0, 0]])
        self.initial_slots = [3, 8]
        self.reference_slots = [9, 10]
        self.records = [[11 + 4 * row + col for col in range(4)] for row in range(2)]
        self.words = (
            self.width ** 2 // 4 + 2 * self.width + self.state.R * self.width
        )

    def tensor(self, value):
        return torch.tensor(value, dtype=torch.int32, device=self.device)

    def random(self, *shape, dtype=torch.bfloat16):
        return torch.randn(
            shape, dtype=dtype, device=self.device, generator=self.rng) * 0.1

    def inputs(self, tokens):
        return (
            self.random(tokens, (2 * self.heads + self.value_heads) * self.width),
            self.random(tokens, self.value_heads, self.gate_width).reshape(
                tokens, self.value_heads * self.gate_width),
            self.random(tokens, self.value_heads),
        )

    def decode(self, inputs, slots):
        out = self.ssm.new_zeros(
            (slots.numel(), self.value_heads, self.width), dtype=torch.bfloat16)
        self.state.decode(self.ssm, *inputs, self.a_log, self.dt_bias, slots, out)
        return out

    def slot_fields(self, index):
        words = self.ssm.view(torch.int32)[index].flatten(1)[:, :self.words]
        return [words] + [getattr(self.state, name)[index] for name in (
            "Kbuf", "Ubuf", "Wbuf", "Pbuf", "Gbuf", "hcnt")]

    def save_reference(self, source, target):
        for src, dst in zip(self.slot_fields(source), self.slot_fields(target)):
            dst.copy_(src)

    def compare_state(self, candidate, reference):
        for got, expected in zip(self.slot_fields(candidate), self.slot_fields(reference)):
            torch.testing.assert_close(got, expected, atol=0, rtol=0)

    def initialize(self, warm):
        self.ssm.zero_()
        for name in ("Kbuf", "Ubuf", "Wbuf", "Pbuf", "Gbuf", "hcnt"):
            getattr(self.state, name).zero_()
        if self.kda:
            self.state.Gbuf.fill_(1)
        else:
            self.state.Pbuf.fill_(1)
        for row, slot in enumerate(self.initial_slots):
            self.ssm[slot].copy_(self.random(
                self.value_heads, self.width, self.width, dtype=torch.float32))
            self.state.quantize(self.ssm, self.tensor([slot]))
            self.save_reference(slot, self.reference_slots[row])
        for step in range(max(warm)):
            inp = self.inputs(3)
            mask = [step < w for w in warm]
            for real in (self.initial_slots, self.reference_slots):
                self.decode(inp, self.tensor([s if m else 0 for s, m in zip(real, mask)] + [0]))
        assert self.state.hcnt[self.initial_slots, 0].tolist() == warm

    def trial(self, warm, lengths, accepted, *, capture=False):
        self.initialize(warm)
        offsets = [0, lengths[0], sum(lengths), sum(lengths)]
        before = [3, 4, 1]
        original = self.inputs(offsets[-1])
        reference_out = torch.empty(
            offsets[-1], self.value_heads, self.width,
            device=self.device, dtype=torch.bfloat16,
        )
        for col in range(4):
            on = [col < l for l in lengths]
            selected = [offsets[r] + col if active else 0 for r, active in enumerate(on)]
            records = tuple(x.index_select(0, self.tensor([*selected, 0]).long()) for x in original)
            out = self.decode(records, self.tensor([
                ref if active else 0 for ref, active in zip(self.reference_slots, on)
            ] + [0]))
            for row, active in enumerate(on):
                if active:
                    reference_out[selected[row]].copy_(out[row])
                    self.save_reference(self.reference_slots[row], self.records[row][col])

        enable_trace()
        params = (self.state, self.ssm, *original, self.a_log, self.dt_bias,
                  self.candidates, self.tensor(offsets), self.tensor(before))
        if capture:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                actual = verify_chain(*params)
            graph.replay()
        else:
            actual = verify_chain(*params)
        trace = drain_trace()
        torch.testing.assert_close(actual, reference_out, atol=0, rtol=0)
        for row, length in enumerate(lengths):
            for col in range(length):
                self.compare_state(1 + 4 * row + col, self.records[row][col])

        # The next call uses vLLM's previous accepted counts to select exactly
        # the same prefix as a fresh one-token author decode from our reference.
        for row, count in enumerate(accepted):
            self.save_reference(self.records[row][count - 1], self.reference_slots[row])
        following = self.inputs(3)
        expected_resume = self.decode(following, self.tensor(self.reference_slots + [0]))[:2]
        actual_resume = verify_chain(
            self.state, self.ssm, *(x[:2] for x in following),
            self.a_log, self.dt_bias, self.candidates,
            self.tensor([0, 1, 2, 2]), self.tensor([*accepted, 1]),
        )
        torch.testing.assert_close(actual_resume, expected_resume, atol=0, rtol=0)
        for row, ref in enumerate(self.reference_slots):
            self.compare_state(1 + 4 * row, ref)
        return dict(
            start_hcnt=warm, lengths=lengths, accepted=accepted,
            candidate_outputs_exact=True, resumed_outputs_exact=True,
            all_candidate_and_resumed_state_bits_exact=True,
            cuda_graph_replay=capture, path_trace=trace,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--model", choices=("gdn", "kda"), default="gdn")
    parser.add_argument("--graph", action="store_true")
    args = parser.parse_args()
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability(0) != (12, 0):
        raise RuntimeError("Expected one visible SM120 CUDA device")
    tune_sm120()
    replay = AuthorReplay(args.model)
    trials = [
        replay.trial([14, 13], [4, 4], [1, 4]),
        replay.trial([14, 13], [4, 4], [2, 2]),
        replay.trial([15, 12], [4, 2], [4, 1]),
    ]
    assert any(e["boundary_heads"] > 0 for t in trials for e in t["path_trace"])
    if args.graph:
        trials.append(replay.trial([14, 13], [4, 4], [1, 4], capture=True))
    payload = dict(
        model=replay.model, scope="deterministic author-kernel fixture",
        gpu=torch.cuda.get_device_name(0), torch=torch.__version__,
        tilelang=importlib.metadata.version("tilelang"),
        author_commit="cd137e74928ce7284aef087233a390360d3ff073",
        graph_replay=args.graph, trials=trials,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as file:
        json.dump(payload, file, indent=2)
        file.write("\n")


if __name__ == "__main__":
    main()
