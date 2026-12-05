"""Use the existing SGLang 0C prefill and dispatch with a different physical checkpoint."""
import os

import torch

from codec import Checkpoint


class Layer:
    def __init__(self, heads, unused_hadamard):
        self.codec = Checkpoint(heads, "cuda")
        self.shadow = None

    def prefill(self, fn, dispatcher, kw):
        assert kw["cache_indices"].numel() == 1 and not kw.get("return_intermediate_states", False)
        state = torch.zeros((1, self.codec.heads, 128, 128), device="cuda", dtype=torch.float32)
        result = fn(dispatcher, **dict(kw, v=kw["v"].contiguous(), ssm_states=state,
                                        cache_indices=torch.zeros_like(kw["cache_indices"])))
        self.codec.window.reset()
        self.codec.write(state[0])
        if self.shadow is not None:
            from qualify_codec import compare_pack, reconstructed
            self.shadow["packs"] = {"prefill": compare_pack(self.codec, state[0], 3)}
            self.shadow["state"] = reconstructed(self.codec)
            self.shadow["steps"] = []
        return result

    def step(self, codec, kw):
        if self.shadow is None:
            return codec.decode(kw)
        from qualify_codec import compare_pack, reconstructed, relative, update
        predicted, readout = update(self.shadow["state"], kw)
        out, traced = codec.decode(kw, trace=True)
        clock = int(codec.window.clock.item())
        errors = dict(clock=clock, state=relative(traced, predicted),
                      readout=relative(out.reshape(codec.heads, 128), readout))
        assert errors["state"] < .0002 and errors["readout"] < .006, errors
        self.shadow["steps"].append(errors)
        if clock % 16 == 0:
            self.shadow["packs"][str(clock)] = compare_pack(codec, traced, 1)
            self.shadow["state"] = reconstructed(codec)
        else:
            self.shadow["state"] = predicted
        return out

    def verify(self, kw):
        raise RuntimeError("This campaign uses ordinary decoding only")


def install():
    import spec_adapter
    assert os.environ["STAGE0_MODEL"] == "kda" and os.environ["STAGE0_SPEC_ON"] == "0"
    spec_adapter.Layer = Layer
    spec_adapter.install()
