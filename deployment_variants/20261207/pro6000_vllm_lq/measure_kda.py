"""Use the causal width-four MLA graph layout for Ling's native target attention."""

import json
import os
from pathlib import Path
import sys

from measure import STEPS, main, save


if __name__ == "__main__":
    os.environ.update(VLLM_USE_V2_MODEL_RUNNER="0", VLLM_ENABLE_V1_MULTIPROCESSING="0",
                      VLLM_PLUGINS="", VLLM_WORKER_MULTIPROC_METHOD="spawn",
                      FLASHINFER_CUDA_ARCH_LIST="12.0a", VLLM_USE_FLASHINFER_SAMPLER="0",
                      HF_HUB_OFFLINE="1")
    from kda_mla_graph import install_causal_mla_graph
    import torch

    receipt = install_causal_mla_graph()
    before = {}
    reset_peak = torch.cuda.reset_peak_memory_stats

    def begin_timed_window(*args, **kwargs):
        if sys._getframe(1).f_globals.get("__name__") == "measure":
            before.update(receipt())
        return reset_peak(*args, **kwargs)

    torch.cuda.reset_peak_memory_stats = begin_timed_window
    try:
        main()
    finally:
        torch.cuda.reset_peak_memory_stats = reset_peak
    out = Path(sys.argv[sys.argv.index("--out")+1])
    after = receipt()
    batch = int(sys.argv[sys.argv.index("--batch")+1])
    assert after["rounds"]-before["rounds"] == STEPS, (before, after)
    assert batch*4 in after["query_shapes"] and ".layers.23." in after["target_layer"], after
    prefixes = after["first_request_prefixes"]
    assert all(y-x == 1 for x,y in zip(prefixes, prefixes[1:])), after
    save(out/"target_mla_graph.json", dict(before=before, after=after))
