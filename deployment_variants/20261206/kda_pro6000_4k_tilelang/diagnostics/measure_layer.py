"""Shadow one real KDA layer with the old kernel on each identical pre-step state."""
from collections import Counter
import json
from pathlib import Path
import sys

import torch

import measure
import state_adapter
from audit_decode import Audit
from kda_slots_base import KdaStore


def row_error(actual, expected):
    actual = actual.float().flatten(1)
    expected = expected.float().flatten(1)
    return (actual - expected).norm(dim=1) / expected.norm(dim=1).clamp_min(1.e-12)


def instrument():
    stats_by_rows = {}
    initialize = state_adapter.Model.__init__
    install_audit = Audit.install
    finalize_audit = Audit.finalize

    def attach(model, *args, **kwargs):
        initialize(model, *args, **kwargs)
        live = model.layers[0].live
        dense = KdaStore(live.capacity, live.heads)
        step = live.step
        head = torch.arange(live.heads, device="cuda")

        def compared(kw, slots):
            dense.copy_from(live, slots, slots)
            expected = dense.step(kw, slots)
            actual = step(kw, slots)
            safe = slots.long().clamp(min=0)
            clock = live.clock[safe]
            position = (clock - 1).clamp(min=0) % 16
            actual_delta = live.deltas[safe[:, None], head[None, :], position[:, None]]
            exact_delta = dense.deltas[safe[:, None], head[None, :], position[:, None]]
            payload_equal = torch.stack([(a[safe] == b[safe]).flatten(1).all(dim=1)
                                         for a, b in zip(live.packed(), dense.packed())]).all(dim=0)
            actual_gate = live.decays[safe[:, None], head[None, :], position[:, None]]
            exact_gate = dense.decays[safe[:, None], head[None, :], position[:, None]]
            stats_by_rows[slots.numel()] = torch.stack((slots.float(), position.float() + 1,
                row_error(actual[0], expected[0]), row_error(actual_delta, exact_delta),
                (actual[0] == expected[0]).flatten(1).all(dim=1).float(), payload_equal.float(),
                (actual_gate == exact_gate).flatten(1).all(dim=1).float(), (clock == dense.clock[safe]).float(),
                torch.isfinite(actual[0]).flatten(1).all(dim=1).float()), dim=1)
            return actual

        live.step = compared

    def install(audit, scheduler_type):
        install_audit(audit, scheduler_type)
        relay = scheduler_type._relay_forward_payload
        audit.layer_rows = []

        def observed(scheduler, batch, request_indices, result):
            if batch.forward_mode.is_decode() and len(batch.reqs) == measure.BATCH:
                assert result.can_run_cuda_graph
                actual = stats_by_rows[measure.BATCH].detach().cpu().tolist()
                for request, row in zip(batch.reqs, actual):
                    audit.layer_rows.append(dict(request=request.rid, decode_index=len(request.output_ids),
                        slot=int(row[0]), window_step=int(row[1]), output_l2=row[2], update_l2=row[3],
                        output_equal=bool(row[4]), checkpoint_equal=bool(row[5]), gates_equal=bool(row[6]),
                        clock_equal=bool(row[7]), finite=bool(row[8])))
            return relay(scheduler, batch, request_indices, result)

        scheduler_type._relay_forward_payload = observed

    def finalize(audit, reqs, positions):
        finalize_audit(audit, reqs, positions)
        rows = [r for r in audit.layer_rows if positions[r["request"]] <= r["decode_index"] < positions[r["request"]] + audit.steps]
        assert len(rows) == audit.batch * audit.steps
        boundary = [r for r in rows if r["window_step"] == 16]
        ordinary = [r for r in rows if r["window_step"] < 16]
        writes = Counter(row["request"] for row in boundary)
        counts = Counter(row["window_step"] for row in rows)
        report = dict(layer=0, true_batch=audit.batch, graph_steps=audit.steps,
                      mode=state_adapter.ORDINARY_READOUT, source="real KDA projected inputs, same pre-step state",
                      max_ordinary_readout_l2=max(r["output_l2"] for r in ordinary),
                      max_ordinary_update_l2=max(r["update_l2"] for r in ordinary),
                      identical_boundary_output_and_checkpoint=all(r["output_equal"] and r["checkpoint_equal"] for r in boundary),
                      identical_ordinary_gates=all(r["gates_equal"] for r in ordinary),
                      clocks_and_finiteness=all(r["slot"] > 0 and r["clock_equal"] and r["finite"] for r in rows),
                      counts=counts, writes=writes, rows=rows)
        report["passed"] = (len(writes) == audit.batch and set(writes.values()) == {4} and set(counts) == set(range(1,17))
                            and report["max_ordinary_readout_l2"] <= .006 and report["max_ordinary_update_l2"] <= .001
                            and report["identical_boundary_output_and_checkpoint"] and report["identical_ordinary_gates"]
                            and report["clocks_and_finiteness"])
        (audit.out / "same_state_layer.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        assert report["passed"], {key: val for key, val in report.items() if key != "rows"}

    state_adapter.Model.__init__ = attach
    Audit.install = install
    Audit.finalize = finalize


if __name__ in {"__main__", "__mp_main__"}:
    instrument()
    if __name__ == "__main__":
        measure.main()
    else:
        measure.install()
