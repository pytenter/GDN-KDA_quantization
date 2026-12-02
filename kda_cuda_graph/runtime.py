"""Batch-one SGLang decode graphs bound to the physical KDA state of one request."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
import json

import torch

import ling_bench
from kda_fast_state import FusedBank
from mixed import Packed, pack


GRAPH_CONFIG = {"decode": {"backend": "full", "bs": [1], "max_bs": 1},
                "prefill": {"backend": "disabled"}}


@contextmanager
def delayed_graph_startup():
    """Use the native graph runner only after installing the study's recurrent bank."""
    from sglang.srt.model_executor.model_runner import ModelRunner

    read = ling_bench.read
    initialize = ModelRunner.init_cuda_graphs

    def graph_contract(path):
        data = read(path)
        if Path(path).name == "REAL_MODEL_EXECUTION_CONTRACT.json":
            flags = list(data["common_server_args"])
            assert flags.count("--disable-cuda-graph") == 1 and "--cuda-graph-config" not in flags
            pos = flags.index("--disable-cuda-graph")
            flags[pos:pos + 1] = ["--cuda-graph-config", json.dumps(GRAPH_CONFIG, separators=(",", ":"))]
            return {**data, "common_server_args": flags}
        return data

    def defer(model_runner, capture_decode_cuda_graph=True):
        return initialize(model_runner, capture_decode_cuda_graph=False)

    with patch.object(ling_bench, "read", graph_contract), patch.object(ModelRunner, "init_cuda_graphs", defer):
        yield


def copy_state(target, source):
    if isinstance(target, Packed):
        assert isinstance(source, Packed)
        for field in ("high", "codes", "scale"):
            getattr(target, field).copy_(getattr(source, field))
    else:
        target.copy_(source)


class GraphBank(FusedBank):
    def __init__(self, model, method, fit):
        super().__init__(model, method, fit)
        self.wrapper = model.graph_wrapper
        self.runner = self.wrapper.torch_runner
        self.layers = tuple(model.layers)
        self.positions = {layer: k for k, layer in enumerate(self.layers)}
        self.device_counts = torch.zeros(len(self.layers), device="cuda", dtype=torch.int32)
        self.slots = {}
        self.replays = 0
        self.recording = False

    def hook(self, name, fn, dispatcher, kw):
        layer = self.layer
        if name != "extend" and not self.recording:
            raise RuntimeError(f"Unexpected eager decode of KDA layer {layer}")
        result = super().hook(name, fn, dispatcher, kw)
        slot = self.slots[layer]
        if self.values[layer] is not slot:
            copy_state(slot, self.values[layer])
            self.values[layer] = slot
        if self.recording:
            assert name != "extend"
            # Captured on device after the actual write, including native FP controls.
            self.device_counts[self.positions[layer]].add_(1)
        return result

    def __enter__(self):
        super().__enter__()
        self.eager = self.runner.decode_cuda_graph_runner
        try:
            zero = torch.zeros(self.shape, device="cuda", dtype=torch.float32)
            self.slots = {i: zero.clone() if self.full else pack(zero, self.parts[i]) for i in self.layers}
            del zero
            self.values.update(self.slots)
            rng = torch.cuda.get_rng_state()
            self.recording = True
            self.runner.init_decode_cuda_graph()
            torch.cuda.synchronize()
            self.recording = False
            graph = self.runner.decode_cuda_graph_runner
            assert graph is not None and graph.capture_bs == [1], getattr(graph, "capture_bs", None)
            self.captured = {i: self.first[i, "decode"] for i in self.layers}
            execute = graph.execute
            self.stack.enter_context(patch.object(graph, "execute", lambda *a, **kw: self.replay(execute, *a, **kw)))
            self.device_counts.zero_()
            self.values.clear()
            self.reads.clear()
            self.writes.clear()
            self.calls.clear()
            self.first.clear()
            self.wrapper.clear()
            for conv in self.runner.req_to_token_pool.mamba_pool.mamba_cache.conv:
                conv.zero_()
            torch.cuda.set_rng_state(rng)
            return self
        except BaseException:
            self.runner.decode_cuda_graph_runner = self.eager
            self.stack.close()
            raise

    def replay(self, execute, *args, **kwargs):
        if set(self.values) != self.positions.keys():
            raise RuntimeError("Attempt to replay before every prefill state was installed")
        result = execute(*args, **kwargs)
        self.replays += 1
        self.reads.update(self.layers)
        self.writes.update(self.layers)
        if self.replays == 1:
            for i in self.layers:
                self.first[i, "decode"] = dict(self.captured[i], execution="SGLang full CUDA Graph")
                self.first[i, "first_read"] = dict(source="prefill", execution="cuda_graph")
        return result

    def __exit__(self, typ, value, tb):
        try:
            if typ is None:
                observed = self.device_counts.cpu().tolist()
                if observed != [self.replays] * len(self.layers):
                    raise RuntimeError(("KDA device writes disagree with graph dispatch", observed, self.replays))
                if any(self.reads[i] != self.replays or self.writes[i] != self.replays + 1 for i in self.layers):
                    raise RuntimeError("KDA graph failed to consume the prefill state on every step")
        finally:
            self.runner.decode_cuda_graph_runner = self.eager
            self.stack.close()
