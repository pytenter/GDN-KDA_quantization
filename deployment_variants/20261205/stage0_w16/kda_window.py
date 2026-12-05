"""Production R128 KDA decode, retaining the original deterministic reduction and V rotation."""
import torch
import triton
import triton.language as tl
from sglang.kernels.ops.attention.fla.op import exp
from kda_fast_state import CompactLayer, _native_dot, _hadamard
from window_kernel import Window, materialize, finish


@triton.jit
def _step_window(QKV, A, B, LOG_A, BIAS, LO, SCALES, KEYS, DELTAS, DECAYS, CLOCK, DENSE,
                 OUT, TRACE, H: tl.constexpr, HQ: tl.constexpr, BASIS: tl.constexpr,
                 LOWER: tl.constexpr, Q_SCALE: tl.constexpr, WIDTH: tl.constexpr,
                 ORACLE: tl.constexpr, DEBUG: tl.constexpr):
    h = tl.program_id(0)
    k, v = tl.arange(0, 128), tl.arange(0, 128)
    pos = tl.load(CLOCK) % WIDTH
    qhead = h // (H // HQ)
    q = tl.load(QKV + qhead * 128 + k).to(tl.float32)
    key = tl.load(QKV + (HQ + qhead) * 128 + k).to(tl.float32)
    q = q / tl.sqrt(tl.sum(_native_dot(q[None, :], q[None, :], 1), 0) + 1e-6)
    key = key / tl.sqrt(tl.sum(_native_dot(key[None, :], key[None, :], 1), 0) + 1e-6)
    q *= Q_SCALE
    val = tl.load(QKV + (2 * HQ + h) * 128 + v).to(tl.float32)
    if BASIS == "H":
        val = _hadamard(val, v)
    val = val.to(QKV.dtype.element_ty).to(tl.float32)
    gate = tl.load(A + h * 128 + k).to(tl.float32) + tl.load(BIAS + h * 128 + k).to(tl.float32)
    loga = tl.load(LOG_A + h).to(tl.float32)
    if LOWER is not None:
        g = LOWER * tl.sigmoid(tl.exp(loga) * gate)
    else:
        g = -tl.exp(loga) * tl.where(gate <= 20., tl.log(1. + tl.exp(gate)), gate)
    beta = tl.sigmoid(tl.load(B + h).to(tl.float32))
    decay = exp(g)
    state = materialize(LO, SCALES, KEYS, DELTAS, DECAYS, DENSE, h, k, v, pos, True, WIDTH, ORACLE)
    state *= decay[None, :]
    residual = (val - _native_dot(state, tl.broadcast_to(key[None, :], (128, 128)), 128)) * beta
    state = tl.fma(residual[:, None], key[None, :], state)
    core = _native_dot(state, tl.broadcast_to(q[None, :], (128, 128)), 128).to(QKV.dtype.element_ty).to(tl.float32)
    if BASIS == "H":
        core = _hadamard(core, v)
    tl.store(OUT + h * 128 + v, core)
    if DEBUG:
        tl.store(TRACE + (h * 128 + v[:, None]) * 128 + k[None, :], state)
    finish(LO, SCALES, KEYS, DELTAS, DECAYS, DENSE, state, key, residual, decay, h, k, v, pos,
           0, True, WIDTH, ORACLE)


class KdaWindow(CompactLayer):
    oracle = False
    width = 16

    def __init__(self, part, basis):
        super().__init__(part, basis)
        assert self.n == 0 and part.layout == "row_r" and self.basis in ("I", "H")
        self.window = Window(self.h, part.high.device, True, self.oracle, self.width)

    def step(self, p, kw, trace=False):
        qkv, a, b = kw["mixed_qkv"], kw["a"], kw["b"]
        hq, rem = divmod(qkv.size(1) - self.h * 128, 256)
        assert qkv.shape[0] == 1 and not rem and hq > 0 and self.h % hq == 0
        assert p.codes.is_contiguous() and p.scale.is_contiguous()
        out = qkv.new_empty((1, 1, self.h, 128))
        traced = qkv.new_empty((self.h, 128, 128), dtype=torch.float32) if trace else out
        _step_window[(self.h,)](qkv, a, b, kw["A_log"], kw["dt_bias"], p.codes, p.scale,
            *self.window.inputs(), out, traced, self.h, hq, self.basis, kw.get("lower_bound"),
            kw["scale"], self.width, self.oracle, trace, num_warps=8)
        self.window.clock.add_(1)
        return (out, traced) if trace else out


class DenseReference(KdaWindow):
    oracle = True


class EveryTokenReference(KdaWindow):
    width = 1
