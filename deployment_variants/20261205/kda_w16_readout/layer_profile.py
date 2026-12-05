"""Qualification and interleaved SM89 replay of the three Layer 0 routes."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median

import torch
from sglang.srt.layers.attention.linear.kernels.kda_triton import TritonKDAKernel

from leap_codec import Checkpoint
from leap_readout import ReadoutCheckpoint, dense_correction, packed_state


ARMS = ("native_fp32", "lq_dense_w16", "lq_readout_w16")
ORDERS = ("ABC", "BCA", "CAB", "CBA", "ACB", "BAC")
FIELDS = ("codes", "sk", "sv", "u", "q")
WINDOW = ("keys", "deltas", "decays", "clock")
ANCHORS = (1, 4, 8, 12, 15, 16, 17)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def tensors(codec):
    return codec.fields() + tuple(getattr(codec.window, k) for k in WINDOW)


def restore(dest, source):
    for dst, src in zip(tensors(dest), tensors(source), strict=True):
        dst.copy_(src)


def difference(left, right):
    lf, rf = left.float(), right.float()
    diff = (lf - rf).flatten()
    return dict(bit_identical=bool(torch.equal(left, right)),
                unequal=int(torch.count_nonzero(left != right)),
                nonfinite_left=int((~torch.isfinite(left)).sum()),
                nonfinite_right=int((~torch.isfinite(right)).sum()),
                abs_max=float(diff.abs().max()),
                relative_l2=float(diff.norm() / lf.norm().clamp_min(1.e-30)))


@torch.inference_mode()
def main(infile, folder):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.get_device_capability() == (8, 9)
    data = torch.load(infile, map_location="cpu", weights_only=True)
    native = TritonKDAKernel()
    assert data["native_kernel"] == type(native).__name__ and native.supports_packed_decode
    initial = data["state"].cuda()
    assert initial.shape == (1, 16, 128, 128) and initial.dtype == torch.float32
    meta = data["meta"]
    gates = {name: value.cuda() for name, value in data["fixed"].items()}
    drives = [dict(**{k: row[k].cuda() for k in ("mixed_qkv", "a", "b")}, **gates, **meta)
              for row in data["rows"]]
    steps = len(drives)
    assert steps >= 256 and steps % 16 == 0
    fp = torch.empty_like(initial)
    slots = torch.zeros(1, dtype=torch.int64, device="cuda")
    reference = Checkpoint(16, "cuda")
    reference.write(initial[0])
    b = Checkpoint(16, "cuda")
    c = ReadoutCheckpoint(16, "cuda")
    isolated = ReadoutCheckpoint(16, "cuda")
    for codec in (reference, b, c, isolated):
        assert codec.window.width == 16 and codec.window.dense is None
        assert tuple(t.dtype for t in codec.fields()) == (
            torch.int8, torch.float32, torch.float32, torch.float16, torch.float16)
        assert codec.u.shape == codec.q.shape == (16, 4, 128)
    codecs = {ARMS[1]: b, ARMS[2]: c}

    def reset(arm):
        if arm == ARMS[0]:
            fp.copy_(initial)
        else:
            restore(codecs[arm], reference)
        torch.cuda.synchronize()

    def step(arm, i):
        args = drives[i]
        if arm == ARMS[0]:
            return native.packed_decode(**args, ssm_states=fp, cache_indices=slots)
        return codecs[arm].decode(args)

    for arm in ARMS:
        reset(arm)
    outputs = {arm: [] for arm in ARMS}
    checkpoint_steps = {arm: [] for arm in ARMS[1:]}
    individual, boundaries = [], []
    for i in range(steps):
        pos = i % 16
        before = {arm: tuple(t.clone() for t in codec.fields()) for arm, codec in codecs.items()}
        if i+1 in ANCHORS:
            restore(isolated, b)
            if pos == 15:
                old_u = dense_correction(b, drives[i])
                new_u = dense_correction(isolated, drives[i])
            new_y, new_state = isolated.decode(drives[i], trace=True)
            old_y, old_state = b.decode(drives[i], trace=True)
            if pos < 15:
                old_u, new_u = b.window.deltas[:, pos], isolated.window.deltas[:, pos]
                witness = {k: difference(getattr(b.window, k)[:, pos], getattr(isolated.window, k)[:, pos])
                           for k in ("keys", "deltas", "decays")}
            else:
                witness = {k: difference(a, b) for k, a, b in zip(FIELDS, b.fields(), isolated.fields())}
            individual.append(dict(step=i+1, position=pos+1, correction=difference(old_u, new_u),
                output=difference(old_y, new_y), state=difference(old_state, new_state), stored=witness,
                same_input_checkpoint=True, clock=int(isolated.window.clock.item())))
            outputs[ARMS[1]].append(old_y)
        elif pos == 15:
            old_y, old_state = b.decode(drives[i], trace=True)
            outputs[ARMS[1]].append(old_y)
        else:
            outputs[ARMS[1]].append(step(ARMS[1], i))
        outputs[ARMS[0]].append(step(ARMS[0], i))
        if pos == 15:
            new_y, new_state = c.decode(drives[i], trace=True)
            outputs[ARMS[2]].append(new_y)
            boundaries.append(dict(step=i+1, packed_state=difference(packed_state(b), packed_state(c)),
                                   prepack_state=difference(old_state, new_state)))
        else:
            outputs[ARMS[2]].append(step(ARMS[2], i))
        for arm, codec in codecs.items():
            assert int(codec.window.clock.item()) == i+1
            changed = [k for k, old, new in zip(FIELDS, before[arm], codec.fields()) if not torch.equal(old, new)]
            assert bool(changed) == (pos == 15), (arm, i, changed)
            if changed:
                checkpoint_steps[arm].append({"step": i+1, "fields": changed})
    stacked = {arm: torch.stack(outputs[arm]) for arm in ARMS}
    refs = torch.stack([row["native_readout"] for row in data["rows"]]).cuda()
    assert torch.equal(stacked[ARMS[0]], refs)
    dense_rel = difference(stacked[ARMS[0]], stacked[ARMS[1]])
    direct_rel = difference(stacked[ARMS[0]], stacked[ARMS[2]])
    incremental = difference(stacked[ARMS[1]], stacked[ARMS[2]])
    per_step = [difference(old, new) for old, new in zip(stacked[ARMS[1]], stacked[ARMS[2]])]
    gate_failures = []
    if not all(row["output"]["relative_l2"] < .004 and row["correction"]["relative_l2"] < .001
               and row["state"]["relative_l2"] < .001 and row["clock"] == row["step"] for row in individual):
        gate_failures.append("single-step readout or correction tolerance")
    boundary = next(row for row in individual if row["position"] == 16)
    if not (boundary["output"]["bit_identical"] and boundary["state"]["bit_identical"]
            and all(row["bit_identical"] for row in boundary["stored"].values())):
        gate_failures.append("isolated boundary arithmetic")
    if any(not row["stored"]["keys"]["bit_identical"] or not row["stored"]["decays"]["bit_identical"]
           for row in individual if row["position"] < 16):
        gate_failures.append("key or gate semantics")
    if incremental["relative_l2"] > max(.003, 2.5*dense_rel["relative_l2"]):
        gate_failures.append("cumulative readout tolerance")
    if max(row["packed_state"]["relative_l2"] for row in boundaries) > .01:
        gate_failures.append("reconstructed packed boundary tolerance")
    if not all(torch.isfinite(y).all() for y in stacked.values()) or not all(
            torch.isfinite(t).all() for codec in codecs.values() for t in tensors(codec)):
        gate_failures.append("nonfinite")
    qualification = dict(steps=steps, input_sha256=data["input_sha256"],
        prefix_sha256=data["prefix_sha256"], prefill_sha256=data["captured_prefill_sha256"],
        native_kernel=type(native).__name__, native_matches_archived_exactly=True,
        same_input_steps=individual, checkpoints=checkpoint_steps,
        packed_boundary_checks=boundaries,
        dense_vs_native=dense_rel, readout_vs_native=direct_rel, readout_vs_dense=incremental,
        first_layer_output_difference=next((i+1 for i, e in enumerate(per_step) if not e["bit_identical"]), None),
        max_step_readout_vs_dense=max(e["relative_l2"] for e in per_step),
        qualified=not gate_failures, gate_failures=gate_failures)
    write_json(folder/"layer_qualification.json", qualification)
    assert not gate_failures, gate_failures
    print("layer numerical qualification passed", flush=True)

    # Timing graphs omit all diagnostic reads and trace outputs.
    graphs = {}
    for arm in ARMS:
        reset(arm)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for i in range(steps):
                step(arm, i)
        for _ in range(2):
            reset(arm)
            graph.replay()
            torch.cuda.synchronize()
        graphs[arm] = graph
    rows = []
    for pair, order in enumerate(ORDERS, 1):
        for code in order:
            arm = ARMS[ord(code)-ord("A")]
            reset(arm)
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            graphs[arm].replay()
            end.record()
            end.synchronize()
            elapsed = start.elapsed_time(end)
            actual_clock = int(codecs[arm].window.clock.item()) if arm in codecs else None
            assert actual_clock is None or actual_clock == steps
            rows.append(dict(pair=pair, order=order, arm=arm, tokens=steps,
                 elapsed_ms=elapsed, us_per_token=1000*elapsed/steps,
                 w16_writes=actual_clock//16 if actual_clock is not None else None))
    write_csv(folder/"layer_timing.csv", rows)

    # An independent 16-step graph with an event on each phase boundary.
    phase_indices = (0, 4, 11, 15, 16)
    phase_labels = ("first_1_4", "middle_5_11", "late_12_15", "boundary_16")
    stage_graphs = {}
    for arm in ARMS:
        reset(arm)
        marks = {i: torch.cuda.Event(enable_timing=True, external=True) for i in phase_indices}
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            marks[0].record()
            for i in range(16):
                step(arm, i)
                if i+1 in marks:
                    marks[i+1].record()
        stage_graphs[arm] = (graph, marks)
    diagnostic = []
    for pair in range(1, 13):
        order = ORDERS[(pair-1) % len(ORDERS)]
        for code in order:
            arm = ARMS[ord(code)-ord("A")]
            reset(arm)
            graph, marks = stage_graphs[arm]
            graph.replay()
            torch.cuda.synchronize()
            if arm in codecs:
                assert int(codecs[arm].window.clock.item()) == 16
            for label, start, end in zip(phase_labels, phase_indices[:-1], phase_indices[1:]):
                elapsed = 1000*marks[start].elapsed_time(marks[end])
                diagnostic.append(dict(pair=pair, order=order, arm=arm, phase=label,
                    tokens=end-start, elapsed_us=elapsed, us_per_token=elapsed/(end-start)))
            elapsed = 1000*marks[0].elapsed_time(marks[16])
            diagnostic.append(dict(pair=pair, order=order, arm=arm, phase="diagnostic_w16",
                                    tokens=16, elapsed_us=elapsed, us_per_token=elapsed/16))
    write_csv(folder/"phase_timing.csv", diagnostic)
    medians = {arm: median(row["us_per_token"] for row in rows if row["arm"] == arm) for arm in ARMS}
    write_json(folder/"layer_gate.json", dict(medians_us=medians,
        advance_to_model_timing=medians[ARMS[2]]<medians[ARMS[1]]))
    print(f"layer complete: {medians}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("capture", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    main(args.capture, args.output)
