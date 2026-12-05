"""Bind physical LeapQuant W16 to ordinary and transactional NEXTN decode."""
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
        if adapter.KIND == "gdn":
            from gdn_leap import GdnCheckpoint
            self.codec = GdnCheckpoint(heads, "cuda")
        else:
            self.codec = Checkpoint(heads, "cuda")
        self.live = {name: getattr(self.codec, name) for name in PACKED}
        self.live.update({name: getattr(self.codec.window, name) for name in WINDOW})
        self.staged = {}
        self.candidates = []
        self.audit_inputs = None
        self.observed = set()
        if os.environ["STAGE0_SPEC_ON"] == "1":
            self.staged = {name: value.new_empty((adapter.DEPTH, *value.shape))
                           for name, value in self.live.items()}
            for step in range(adapter.DEPTH):
                fields = {name: value[step] for name, value in self.staged.items()}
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
        args = dict(kw, ssm_states=state, cache_indices=torch.zeros_like(kw["cache_indices"]))
        if adapter.KIND == "kda":
            args["v"] = kw["v"].contiguous()
        output = fn(dispatcher, **args)
        self.codec.window.reset()
        self.codec.write(state[0])
        return output

    def step(self, codec, kw):
        self.observed.add(codec.codes.data_ptr())
        return codec.decode(kw)


def install(model, arm):
    if getattr(install, "installed", False):
        return
    install.installed = True
    adapter.Layer = LeapLayer
    adapter.install()
    speculative = arm in ("full", "rift")
    reference = os.environ.get("DUAL_NATIVE_REFERENCE") == "1"
    if speculative and not reference:
        from fast_verify import install as install_split_verify
        install_split_verify()
    if speculative:
        if model == "gdn":
            from qwen_hooks import install as install_qwen_sampling
            install_qwen_sampling()
        else:
            from draft import install as install_draft
            install_draft()
    from sglang.srt.model_executor.model_runner import ModelRunner

    original = ModelRunner.forward
    published = False

    def forward(runner, batch, *args, **kwargs):
        nonlocal published
        result = original(runner, batch, *args, **kwargs)
        manager = adapter.MANAGER
        checking = batch.forward_mode.is_target_verify() if speculative else batch.forward_mode.is_decode()
        if published or not manager or manager.runner is not runner or not checking:
            return result
        layers = {}
        expected = (torch.int8, torch.float32, torch.float32, torch.float16, torch.float16)
        for i, layer in manager.layers.items():
            assert layer.codec.window.width == 16 and layer.codec.window.dense is None
            assert tuple(layer.live[name].dtype for name in PACKED) == expected
            staged = [fields for _, fields in layer.candidates]
            assert len(staged) == (4 if speculative else 0)
            used = staged if speculative else [layer.live]
            assert all(fields["codes"].data_ptr() in layer.observed for fields in used)
            layers[i] = {name: dict(shape=list(value.shape), dtype=str(value.dtype),
                                   bytes=value.numel() * value.element_size())
                         for name, value in layer.live.items()}
        assert len(layers) == (24 if model == "gdn" else 18)
        adapter.note("physical.json", dict(window=16, basis="native", leapquant_rank=4, exact_sm89=True,
                     graph=bool(result.can_run_graph), speculative_stage_slots=4 if speculative else 0,
                     dense_state=False, layers=layers))
        if speculative:
            route = "native_serial_extend" if reference else "four causal split-KV decode rows"
            attention = dict(path=route, cuda_graph=bool(result.can_run_graph), deterministic=False)
            if not reference:
                assert len(install_split_verify.layers) == (8 if model == "gdn" else 6)
                attention["layers"] = sorted(install_split_verify.layers)
                if os.environ.get("DUAL_GATE")=="1":
                    gate_stats = {i: x.detach().float().cpu().tolist() for i,x in install_split_verify.errors.items()}
                    attention["same_kv_attention_l2_by_layer_and_row"] = gate_stats
                    assert set(gate_stats)==install_split_verify.layers
                    # Validate the real CUDA Graph replay. Its synthetic capture
                    # inputs do not describe a committed sequence.
                    assert all(0 <= error < .007 for row in gate_stats.values() for error in row), gate_stats
            adapter.note("target-attention.json", attention)
            if reference or os.environ.get("DUAL_GATE")=="1":
                from pathlib import Path
                import numpy as np
                root = Path(os.environ["STAGE0_SPEC_EVIDENCE"])
                np.savez(root/"first-verify.npz", input_ids=batch.input_ids.detach().cpu().numpy(),
                         positions=batch.positions.detach().cpu().numpy(),
                         logits=result.logits_output.next_token_logits.detach().float().cpu().numpy())
        published = True
        return result

    ModelRunner.forward = forward
