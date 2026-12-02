"""Use the verified 4090 Philox layout for this model's batch-one FP32 categorical draw."""
import ctypes
from functools import lru_cache
import hashlib
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
VOCAB = 248320


@lru_cache(maxsize=1)
def library():
    assert torch.__version__ == "2.9.1+cu128" and torch.cuda.device_count() == 1
    device = torch.cuda.get_device_properties(0)
    assert (device.major, device.minor, device.multi_processor_count) == (8, 9, 80)
    lib = ctypes.CDLL(str(HERE / "qwen_noise.so"))
    lib.fill_qwen_noise.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint64,
                                    ctypes.c_uint64, ctypes.c_void_p]
    lib.fill_qwen_noise.restype = ctypes.c_int
    return lib


def noise_like(probs, generator):
    assert probs.shape == (1, VOCAB) and probs.dtype == torch.float32 and probs.is_cuda and probs.is_contiguous()
    device = generator.device
    assert device.type == "cuda" and probs.device.index == (torch.cuda.current_device() if device.index is None else device.index)
    assert not torch.cuda.is_current_stream_capturing()
    noise = torch.empty_like(probs)
    offset = generator.get_offset()
    result = library().fill_qwen_noise(noise.data_ptr(), VOCAB, generator.initial_seed(), offset,
                                      torch.cuda.current_stream(probs.device).cuda_stream)
    if result != 0:
        raise RuntimeError(f"4090 Philox CUDA launch returned {result}")
    # One curand_uniform4 call per reference thread for this fixed vocabulary.
    generator.set_offset(offset + 4)
    return noise


class SamplerTorch:
    def __getattr__(self, name):
        return getattr(torch, name)

    def multinomial(self, probs, *, num_samples, generator):
        assert num_samples == 1
        low, high = torch.aminmax(probs)
        torch._assert_async((low >= 0) & (high > 0) & high.isfinite(), "Invalid categorical probabilities")
        noise = noise_like(probs, generator)
        torch.div(probs, noise, out=noise)
        return noise.argmax(-1, keepdim=True)


def bind(fixture_module):
    original = fixture_module.official
    if getattr(original, "_reference_grid", False):
        return original
    def official():
        module = original()
        assert module.torch is torch
        module.torch = SamplerTorch()
        return module
    official._reference_grid = True
    fixture_module.official = official
    return official


def identity():
    files = ("qwen_rng.py", "noise.cu", "qwen_noise.so")
    return dict(reference="RTX 4090", threads_per_block=256, blocks=768, vocab=VOCAB,
                source_sha256={name:hashlib.sha256((HERE/name).read_bytes()).hexdigest() for name in files})
