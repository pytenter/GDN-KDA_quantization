"""Production C128 GDN decode with the validated parent's Q/K basis and update order."""
import torch
import triton
import triton.language as tl

from gdn_fast_state import LayerState, _hadamard
from window_kernel import Window, materialize, finish


@triton.jit
def _step_window(QKV, A, B, LOG_A, BIAS, LO, SCALES, KEYS, DELTAS, DECAYS, CLOCK, DENSE,
                 OUT, TRACE, NK: tl.constexpr, NV: tl.constexpr, BASIS: tl.constexpr,
                 BV: tl.constexpr, WIDTH: tl.constexpr, ORACLE: tl.constexpr, DEBUG: tl.constexpr):
    h, tile = tl.program_id(0), tl.program_id(1)
    k = tl.arange(0, 128)
    v = tile * BV + tl.arange(0, BV)
    pos = tl.load(CLOCK) % WIDTH
    qhead = h // (NV // NK)
    q = tl.load(QKV + qhead * 128 + k).to(tl.float32)
    key = tl.load(QKV + (NK + qhead) * 128 + k).to(tl.float32)
    q = q / tl.sqrt(tl.sum(q * q, 0) + 1e-6)
    key = key / tl.sqrt(tl.sum(key * key, 0) + 1e-6)
    if BASIS == "H":
        q = _hadamard(q, k)
        key = _hadamard(key, k)
    q *= 0.08838834764831845
    val = tl.load(QKV + (2 * NK + h) * 128 + v).to(tl.float32)
    x = tl.load(A + h).to(tl.float32) + tl.load(BIAS + h).to(tl.float32)
    softplus = tl.where(x <= 20., tl.log(1. + tl.exp(x)), x)
    decay = tl.exp(-tl.exp(tl.load(LOG_A + h).to(tl.float32)) * softplus)
    beta = tl.sigmoid(tl.load(B + h).to(tl.float32)).to(B.dtype.element_ty).to(tl.float32)
    state = materialize(LO, SCALES, KEYS, DELTAS, DECAYS, DENSE, h, k, v, pos, False, WIDTH, ORACLE)
    state *= decay
    residual = (val - tl.sum(state * key[None, :], 1)) * beta
    state = tl.fma(residual[:, None], key[None, :], state)
    tl.store(OUT + h * 128 + v, tl.sum(state * q[None, :], 1))
    if DEBUG:
        tl.store(TRACE + (h * 128 + v[:, None]) * 128 + k[None, :], state)
    finish(LO, SCALES, KEYS, DELTAS, DECAYS, DENSE, state, key, residual, decay,
           h, k, v, pos, tile, False, WIDTH, ORACLE)


class GdnWindow(LayerState):
    oracle = False
    width = 16

    def __init__(self, part, basis, hadamard, sr=None):
        super().__init__(part, basis, hadamard, sr)
        assert self.count == 0 and part.layout == "col" and basis in ("I", "H") and sr is None
        self.window = Window(self.heads, part.high.device, False, self.oracle, self.width)

    def prefill(self, native_vk):
        super().prefill(native_vk)
        self.window.reset()

    def decode(self, qkv, a, b, log_a, bias, trace=False):
        nk, rem = divmod(qkv.numel() // 128 - self.heads, 2)
        assert qkv.shape[0] == 1 and qkv.stride(-1) == 1 and not rem and self.heads % nk == 0
        assert self.packed.codes.is_contiguous() and self.packed.scale.is_contiguous()
        out = qkv.new_empty((1, 1, self.heads, 128))
        traced = qkv.new_empty((self.heads, 128, 128), dtype=torch.float32) if trace else out
        _step_window[(self.heads, 16)](qkv, a, b, log_a, bias, self.packed.codes, self.packed.scale,
            *self.window.inputs(), out, traced, nk, self.heads, self.basis, 8, self.width, self.oracle,
            trace, num_warps=4)
        self.window.clock.add_(1)
        return (out, traced) if trace else out


class DenseReference(GdnWindow):
    oracle = True


class EveryTokenReference(GdnWindow):
    width = 1
