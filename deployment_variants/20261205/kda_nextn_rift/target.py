"""Preserve physical LeapQuant W16 through the original NEXTN commit protocol."""
from copy import copy
import os

import torch

import spec_adapter as adapter
from leap_codec import Checkpoint


PACKED = ("codes", "sk", "sv", "u", "q")
WINDOW = ("keys", "deltas", "decays", "clock")


class LeapLayer(adapter.Layer):
    def __init__(self, heads, unused_hadamard):
        self.heads = heads
        self.codec = Checkpoint(heads, "cuda")
        self.live = {name: getattr(self.codec, name) for name in PACKED}
        self.live.update({name: getattr(self.codec.window, name) for name in WINDOW})
        self.staged = {name: tensor.new_empty((adapter.DEPTH, *tensor.shape))
                       for name, tensor in self.live.items()}
        self.candidates = []
        self.audit_inputs = None
        self.seen = set()
        for index in range(adapter.DEPTH):
            fields = {name: tensor[index] for name, tensor in self.staged.items()}
            candidate = copy(self.codec)
            candidate.window = copy(self.codec.window)
            for name in PACKED:
                setattr(candidate, name, fields[name])
            for name in WINDOW:
                setattr(candidate.window, name, fields[name])
            self.candidates.append((candidate, fields))

    def prefill(self, fn, dispatcher, kw):
        assert kw["cache_indices"].numel() == 1 and not kw.get("return_intermediate_states", False)
        state = torch.zeros((1, self.heads, 128, 128), device="cuda", dtype=torch.float32)
        output = fn(dispatcher, **dict(kw, v=kw["v"].contiguous(), ssm_states=state,
                                        cache_indices=torch.zeros_like(kw["cache_indices"])))
        self.codec.window.reset()
        self.codec.write(state[0])
        return output

    def step(self, codec, kw):
        self.seen.add(codec.codes.data_ptr())
        return codec.decode(kw)


def install():
    if getattr(install, "active", False):
        return
    install.active = True
    from host55_router import install as install_router
    adapter.note("router.json", install_router())
    adapter.Layer = LeapLayer
    adapter.install()
    from target_mla import install as install_target_split
    install_target_split()
    from sglang.srt.layers.attention.triton_backend import TritonAttnBackend
    from sglang.srt.model_executor.model_runner import ModelRunner

    decode = TritonAttnBackend.forward_decode
    target_layers = set()

    def observed_decode(backend, q, k, v, layer, batch, *args, **kwargs):
        if not backend.is_draft_runner and batch.forward_mode.is_target_verify():
            assert backend.enable_deterministic and q.shape[0] == 1 and kwargs["save_kv_cache"] is False
            target_layers.add(int(layer.layer_id))
        return decode(backend, q, k, v, layer, batch, *args, **kwargs)

    TritonAttnBackend.forward_decode = observed_decode
    from draft import install as install_draft
    install_draft()
    forward = ModelRunner.forward
    published = False

    def publish(runner, batch, *args, **kwargs):
        nonlocal published
        result = forward(runner, batch, *args, **kwargs)
        manager = adapter.MANAGER
        if published or not manager or manager.runner is not runner or not batch.forward_mode.is_target_verify():
            return result
        assert result.can_run_graph and len(manager.layers) == 18 and len(target_layers) == 6
        expected = (torch.int8, torch.float32, torch.float32, torch.float16, torch.float16)
        for layer in manager.layers.values():
            assert layer.codec.window.width == 16 and layer.codec.window.dense is None
            assert tuple(layer.live[name].dtype for name in PACKED) == expected
            assert all(fields["codes"].data_ptr() in layer.seen for _, fields in layer.candidates)
        adapter.note("physical.json", dict(window=16, basis="native", leapquant_rank=4, native_dense=False,
                     graph=True, recurrent_layers=18, checkpoint_dtypes=list(map(str, expected)),
                     allowed_prefix_lengths=[1, 2, 3, 4], target_split_kv_layers=sorted(target_layers),
                     target_verifier="four causal split-KV decode rows"))
        published = True
        return result

    ModelRunner.forward = publish
