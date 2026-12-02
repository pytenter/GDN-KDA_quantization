"""Warm the 3090 model on held-out text and check its loaded decode graph before use."""
from pathlib import Path
import os
import sys
import time

from host55 import DEVICES, ROOT55

sys.path[:0] = [str(Path.cwd()), str(ROOT55 / "graph")]
import torch
import graph_run
from endpoint_protocol import FORMAL, content_sha, ints_sha
from kda_fast_state import FusedBank
from kda_fused_audit import trajectory
from plans import methods
from study import digest, panel, read, save_json


def backend(original):
    from sglang.kernels.ops.attention.fla import kda
    from triton.runtime.autotuner import Autotuner

    parent = original()
    source = digest(kda.__file__)
    assert source == "6d37f8f7bdfc5d430090f99106448f4051a9076c6df166fd2b96bafc61c601eb"
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability(0) == (8, 6)
    tuner = kda.kda_gate_chunk_cumsum_vector_kernel.fn
    assert isinstance(tuner, Autotuner)
    selected = [c for c in tuner.configs if c.kwargs == {"BS": 32} and c.num_warps == 4 and c.num_stages == 3]
    assert len(selected) == 1
    # Different tile widths change the floating-point reduction order. A single original
    # configuration also prevents rebenchmarking this prefix scan in each new process.
    tuner.configs = selected
    launch = dict(kernel="kda_gate_chunk_cumsum_vector_kernel", sm=86, BS=32, num_warps=4, num_stages=3,
                  source_sha256=source, selector_sha256=digest(__file__))
    stamp = content_sha(dict(graph=parent["backend_id"], prefill_gate_scan=launch))
    return dict(parent, backend_id="ling-kda-cuda-graph-"+stamp,
                upstream_graph_backend_id=parent["backend_id"], sm86_prefill_gate_scan=launch)


@torch.inference_mode()
def verify_loaded(wrapper, tokenizer, model, fit, runtime, label):
    slot = Path.cwd().name
    assert runtime["gpu"] == DEVICES[slot]
    model.graph_wrapper = wrapper
    case = next(d for d in panel() if d["role"] == "holdout")
    ids = tokenizer(case["text"], add_special_tokens=False).input_ids[:416]
    reference = Path.cwd() / "run/kda_fused/qualification/token_replay.json"
    rows = read(reference)["rows"]
    plans = methods("kda")
    record = dict(run=label, device=runtime["gpu"], backend_id=runtime["backend_id"], reference_sha256=digest(reference),
                  doc=case["id"], text_sha256=case["sha"], pid=os.getpid(), checks={}, passed=False,
                  guard_sha256=digest(__file__))
    out = ROOT55 / "ops/devices" / slot / "loaded-model" / f"{label}-{time.time_ns()}.json"
    for kind, bank, names in (("warmup", FusedBank, ["DAMP16"]), ("graph", graph_run.GraphBank, FORMAL["kda"])):
        for name in names:
            base = rows[f"{case['id']}/{name}"]
            assert ints_sha(ids[:96+base["steps"]]) == base["input_ids_sha256"]
            got = trajectory(wrapper, tokenizer, model, fit, plans[name], bank, ids, 16)
            expected = base["fused"][:17]
            key = f"{kind}/{name}"
            if got != expected:
                record["failure"] = dict(case=key, difference=graph_run.first_difference(expected, got),
                                         first_observed=got[0]["logits"], first_expected=expected[0]["logits"])
                save_json(out, record)
                raise RuntimeError(("loaded-model token replay differs", key, record["failure"]))
            record["checks"][key] = len(got)
    record["passed"] = True
    save_json(out, record)
    print("Loaded model verified against held-out tokens", label, len(record["checks"]), flush=True)


def run(action):
    from unittest.mock import patch
    original = graph_run.ling

    def guarded(mode, tasks, *, bank_type, prepare, metadata, **kwargs):
        def before_batch(wrapper, tokenizer, model, fit, runtime):
            verify_loaded(wrapper, tokenizer, model, fit, runtime, action)
            prepare(wrapper, tokenizer, model, fit, runtime)
        return original(mode, tasks, bank_type=bank_type, prepare=before_batch, metadata=metadata, **kwargs)

    original_backend = graph_run.backend
    with patch.object(graph_run, "ling", guarded), patch.object(graph_run, "backend", lambda: backend(original_backend)):
        graph_run.run(action, None)


if __name__ == "__main__":
    action, = sys.argv[1:]
    if action not in ("qualify", "smoke"):
        raise ValueError(action)
    run(action)
