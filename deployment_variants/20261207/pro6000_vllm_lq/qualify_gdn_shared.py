"""Qualify shared-checkpoint GDN verification against ordered author steps."""

import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path

import torch

import gdn_verify
from gdn_shared_verify import committed_lengths, initialize_shared_slots
from qualify_gdn_verify import AuthorReplay, tune_sm120


WINDOW = 16
SEED = 65007


def exact(actual, expected, label):
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, msg=label)


def slot_snapshot(replay, slot):
    return [field.clone() for field in replay.slot_fields(slot)]


def check_committed(actual, expected, clock, label):
    names = ("checkpoint", "keys", "updates", "weights", "decay", "gates", "counter")
    for name, left, right in zip(names, actual, expected):
        if name == "gates":
            continue  # Scalar GDN has no per-channel gate-history payload.
        if name in {"keys", "updates", "weights"}:
            left, right = left[:, :clock], right[:, :clock]
        exact(left.contiguous().view(torch.uint8), right.contiguous().view(torch.uint8),
              f"{label} accepted {name} bytes")


class GraphVerify:
    def __init__(self, replay, shared, inputs, indices, offsets, previous):
        self.replay = replay
        self.inputs = tuple(t.clone() for t in inputs)
        self.indices = indices.clone()
        self.offsets = offsets.clone()
        self.previous = previous.clone()
        gdn_verify.set_shared_verify(shared)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.out = self.verify()

    def verify(self):
        return gdn_verify.verify_chain(
            self.replay.state, self.replay.ssm, *self.inputs,
            self.replay.a_log, self.replay.dt_bias, self.indices, self.offsets, self.previous,
        )

    def __call__(self, inputs, indices, offsets, previous):
        for target, source in zip(self.inputs, inputs):
            target.copy_(source)
        self.indices.copy_(indices)
        self.offsets.copy_(offsets)
        self.previous.copy_(previous)
        self.graph.replay()
        return self.out


def sequential(replay, inputs, order, offsets, accepts):
    """Produce candidate outputs, retaining only the chosen prefix of each row."""
    outputs = []
    for row, begin, end in zip(order, offsets, offsets[1:]):
        ref = replay.reference_slots[row]
        for pos in range(begin, end):
            one = tuple(t[pos:pos + 1] for t in inputs)
            outputs.append(replay.decode(one, replay.tensor([ref])))
            if pos + 1 == begin + accepts[row]:
                replay.save_reference(ref, replay.records[row][0])
        replay.save_reference(replay.records[row][0], ref)
    return torch.cat(outputs)


def run_trial(warm, first_lengths, first_accepts, *, graph):
    baseline = AuthorReplay("gdn")
    optimized = AuthorReplay("gdn")
    initialize_shared_slots(optimized.state)
    for replay in (baseline, optimized):
        replay.rng.manual_seed(SEED + 1)
        replay.initialize(warm)
    null_slots = [slot_snapshot(replay, 0) for replay in (baseline, optimized)]
    previous = [3, 4]
    clocks = list(warm)
    events = []
    graphs = {}

    # The continuation swaps row order, then exercises short rows without
    # changing their candidate slot identities or committed frontiers.
    rounds = [
        ([0, 1], first_lengths, first_accepts),
        ([1, 0], [4, 4], [4, 1]),
        ([0, 1], [2, 3], [1, 3]),
        ([1, 0], [4, 4], [2, 4]),
        ([0, 1], [1, 1], [1, 1]),
        ([0, 1], [4, 4], [4, 3]),
    ]
    for step, (order, lengths, accepts) in enumerate(rounds):
        offsets = [0, lengths[order[0]], sum(lengths), sum(lengths)]
        inputs = baseline.inputs(offsets[-1])
        candidate_slots = baseline.candidates[[*order, 2]].contiguous()
        starts = baseline.tensor(offsets)
        accepted = baseline.tensor([previous[row] for row in order] + [1])
        expected = sequential(baseline, inputs, order, offsets, accepts)
        trace = {}
        for shared, replay in ((False, baseline), (True, optimized)):
            label = "shared" if shared else "original"
            gdn_verify.set_shared_verify(shared)
            if graph:
                key = (shared, offsets[-1])
                if key not in graphs:
                    graphs[key] = GraphVerify(
                        replay, shared, inputs, candidate_slots, starts, accepted,
                    )
                actual = graphs[key](inputs, candidate_slots, starts, accepted)
            else:
                gdn_verify.enable_trace()
                try:
                    actual = gdn_verify.verify_chain(
                        replay.state, replay.ssm, *inputs, replay.a_log, replay.dt_bias,
                        candidate_slots, starts, accepted,
                    )
                finally:
                    trace[label] = gdn_verify.drain_trace()
            exact(actual, expected, f"{label} candidate/continued output, trial {warm}, round {step}")
            choices = replay.candidates[[*order, 2]].gather(
                1, replay.tensor([accepts[row] - 1 for row in order] + [0]).long()[:, None],
            ).flatten().long()
            lengths_after = committed_lengths(replay.state, replay.ssm, candidate_slots, choices)
            for index, row in enumerate(order):
                expected_clock = (clocks[row] + accepts[row]) % WINDOW
                exact(lengths_after[index], torch.full_like(
                    lengths_after[index], expected_clock),
                    f"{label} accepted-prefix W16 counter, trial {warm}, round {step}, row {row}")

        events.append(dict(
            step=step, row_order=order, before=clocks, lengths=lengths, accepted=accepts,
            crosses_window=[clock + length >= WINDOW for clock, length in zip(clocks, lengths)],
            boundary_position=[WINDOW - clock if clock + length >= WINDOW else None
                               for clock, length in zip(clocks, lengths)],
            outputs_exact=True, accepted_prefix_counters_exact=True, path_trace=trace,
        ))
        previous = accepts
        clocks = [(clock + count) % WINDOW for clock, count in zip(clocks, accepts)]

    for replay, expected in zip((baseline, optimized), null_slots):
        for actual, field in zip(replay.slot_fields(0), expected):
            exact(actual, field, f"null-slot writes, trial {warm}")
    slots = optimized.tensor([4, 7, 0])
    gdn_verify.materialize_shared_slot(optimized.state, optimized.ssm, candidate_slots, slots)
    for row, (slot, clock, ref) in enumerate(zip((4, 7), clocks, baseline.reference_slots)):
        expected = baseline.slot_fields(ref)
        for label, replay in (("original", baseline), ("shared", optimized)):
            check_committed(replay.slot_fields(slot), expected, clock,
                            f"{label}, trial {warm}, row {row}")
    return dict(graph_replay=graph, null_slot_preserved=True,
                terminal_committed_state_exact=True, rounds=events)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability() != (12, 0):
        raise RuntimeError("Expected one visible SM120 CUDA device")
    tune_sm120()

    # Each boundary position occurs in a batch with a fast-path row. The
    # accepted prefix lands before, at, or after the boundary wherever legal.
    trials = [
        run_trial([3, 11], [4, 4], [1, 4], graph=False),
        run_trial([11, 15], [4, 1], [3, 1], graph=False),
    ]
    trials += [
        run_trial([warm, 5], [4, 4], [accepted, 5 - accepted], graph=True)
        for warm in range(12, 16) for accepted in range(1, 5)
    ]
    gpu = torch.cuda.get_device_properties(0)
    payload = dict(
        scope="synthetic post-convolution GDN recurrence with two active rows and one null row",
        comparison="original and shared verify against ordered author steps",
        gpu=gpu.name, uuid=str(gpu.uuid), torch=torch.__version__, tilelang=version("tilelang"),
        source_sha256={p.name: sha256(p.read_bytes()).hexdigest() for p in (
            Path(__file__), Path(gdn_verify.__file__), Path(__file__).with_name("qualify_gdn_verify.py"),
            Path(__file__).with_name("gdn_shared_verify.py"),
        )},
        trials=trials,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
