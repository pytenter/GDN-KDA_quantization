"""Measure SM86 prefill arithmetic for each original gate-scan tile on held-out tokens."""
import sys
from pathlib import Path
from host55 import ROOT55

sys.path[:0] = [str(Path.cwd()), str(ROOT55 / "graph")]
import torch
import graph_run
from kda_fast_state import FusedBank
from kda_fused_audit import trajectory
from plans import methods
from study import read, panel, save_json


@torch.inference_mode()
def check(wrapper, tokenizer, model, fit, runtime):
    from sglang.kernels.ops.attention.fla.kda import kda_gate_chunk_cumsum_vector_kernel
    from triton.runtime.autotuner import Autotuner
    tuner = kda_gate_chunk_cumsum_vector_kernel.fn
    assert isinstance(tuner, Autotuner)
    model.graph_wrapper = wrapper
    doc = next(d for d in panel() if d["role"] == "holdout")
    ids = tokenizer(doc["text"], add_special_tokens=False).input_ids[:416]
    method = methods("kda")["DAMP16"]
    reference = read(Path.cwd()/"run/kda_fused/qualification/token_replay.json")["rows"][doc["id"]+"/DAMP16"]["fused"][:2]
    choices = list(tuner.configs)
    result = {}
    output = ROOT55/"ops"/(Path.cwd().name+"-prefill-gate-tiles.json")
    try:
        for name, configs in [("auto", choices)] + [(str(c.kwargs["BS"])+"x"+str(c.num_warps), [c]) for c in choices]:
            tuner.configs = configs
            rows = trajectory(wrapper, tokenizer, model, fit, method, FusedBank, ids, 1)
            result[name] = dict(first=rows[0]["logits"], after_decode=rows[1]["logits"], exact=reference==rows,
                                selected=str(getattr(tuner,"best_config",None)), first_layer=rows[0]["saved_by_layer"]["0"])
            print("gate tile", name, result[name]["exact"], result[name]["first"], flush=True)
            save_json(output, result)
    finally:
        tuner.configs = choices


if __name__ == "__main__":
    meta = graph_run.backend()
    with graph_run.delayed_graph_startup():
        graph_run.ling("qualify",[], bank_type=graph_run.GraphBank, prepare=check, metadata=meta)
