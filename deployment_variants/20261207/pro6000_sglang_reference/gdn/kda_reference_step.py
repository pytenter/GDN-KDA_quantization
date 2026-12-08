import triton
import triton.language as tl
from kda_reference_math import _native_dot
from sglang.kernels.ops.attention.fla.op import exp

@triton.jit
def _unit(x):
    return x * tl.rsqrt(tl.maximum(tl.sum(x * x, 0), 1.e-30))


@triton.jit
def _subtract_column(x, col):
    return x - tl.sum(x * col, 0) * col


@triton.jit
def _orthogonalize(x0, x1, x2, x3):
    a = _unit(x0)
    b = _unit(_subtract_column(x1, a))
    c = _unit(_subtract_column(_subtract_column(x2, a), b))
    d = _unit(_subtract_column(_subtract_column(_subtract_column(x3, a), b), c))
    return a, b, c, d


@triton.jit
def _read(C, SK, SV, U, Q, h, k, v):
    offset = (h * 128 + v[:, None]) * 128 + k[None, :]
    sk = tl.load(SK + h * 128 + k)
    sv = tl.load(SV + h * 128 + v)
    state = (tl.load(C + offset).to(tl.float32) * (1. / 127.)) * sk[None, :] * sv[:, None]
    for r in tl.static_range(4):
        u = tl.load(U + (h * 4 + r) * 128 + k).to(tl.float32)
        q = tl.load(Q + (h * 4 + r) * 128 + v).to(tl.float32)
        state = tl.fma(q[:, None], u[None, :], state)
    return state


@triton.jit
def _write(state, C, SK, SV, U, Q, START, h, k, v, ITERS: tl.constexpr):
    q0 = tl.load(START + v * 4)
    q1 = tl.load(START + v * 4 + 1)
    q2 = tl.load(START + v * 4 + 2)
    q3 = tl.load(START + v * 4 + 3)
    for _ in tl.static_range(ITERS):
        p0, p1, p2, p3 = _orthogonalize(
            tl.sum(state * q0[:, None], 0), tl.sum(state * q1[:, None], 0),
            tl.sum(state * q2[:, None], 0), tl.sum(state * q3[:, None], 0))
        q0, q1, q2, q3 = _orthogonalize(
            tl.sum(state * p0[None, :], 1), tl.sum(state * p1[None, :], 1),
            tl.sum(state * p2[None, :], 1), tl.sum(state * p3[None, :], 1))
    residual = state
    cols = (q0, q1, q2, q3)
    for r in tl.static_range(4):
        q = cols[r]
        u = tl.sum(state * q[:, None], 0).to(tl.float16)
        q_half = q.to(tl.float16)
        tl.store(U + (h * 4 + r) * 128 + k, u)
        tl.store(Q + (h * 4 + r) * 128 + v, q_half)
        residual = tl.fma(-q_half.to(tl.float32)[:, None], u.to(tl.float32)[None, :], residual)
    sk = tl.maximum(tl.sqrt(tl.sum(tl.abs(residual), 0) * (1. / 128.)), 1.e-12)
    sv = tl.maximum(tl.max(tl.div_rn(tl.abs(residual), sk[None, :]), 1), 1.e-12)
    scaled = tl.div_rn(residual, sk[None, :] * sv[:, None]) * 127.
    rounded = tl.inline_asm_elementwise("cvt.rni.s32.f32 $0, $1;", constraints="=r,f",
                                        args=[scaled], dtype=tl.int32, is_pure=True, pack=1)
    offset = (h * 128 + v[:, None]) * 128 + k[None, :]
    tl.store(C + offset, tl.maximum(-127, tl.minimum(127, rounded)))
    tl.store(SK + h * 128 + k, sk)
    tl.store(SV + h * 128 + v, sv)


@triton.jit
def _prefill(STATE, C, SK, SV, U, Q, START, ITERS: tl.constexpr):
    h = tl.program_id(0)
    k, v = tl.arange(0, 128), tl.arange(0, 128)
    state = tl.load(STATE + (h * 128 + v[:, None]) * 128 + k[None, :])
    _write(state, C, SK, SV, U, Q, START, h, k, v, ITERS)


@triton.jit
def _step(QKV, A, B, LOG_A, BIAS, C, SK, SV, U, Q, START, KEYS, DELTAS, DECAYS,
          CLOCK, OUT, TRACE, H: tl.constexpr, HQ: tl.constexpr, LOWER: tl.constexpr,
          Q_SCALE: tl.constexpr, DEBUG: tl.constexpr):
    h = tl.program_id(0)
    k, v = tl.arange(0, 128), tl.arange(0, 128)
    pos = tl.load(CLOCK) % 16
    qhead = h // (H // HQ)
    query = tl.load(QKV + qhead * 128 + k).to(tl.float32)
    key = tl.load(QKV + (HQ + qhead) * 128 + k).to(tl.float32)
    query = query / tl.sqrt(tl.sum(_native_dot(query[None, :], query[None, :], 1), 0) + 1.e-6)
    key = key / tl.sqrt(tl.sum(_native_dot(key[None, :], key[None, :], 1), 0) + 1.e-6)
    query *= Q_SCALE
    val = tl.load(QKV + (2 * HQ + h) * 128 + v).to(tl.float32)
    gate = tl.load(A + h * 128 + k).to(tl.float32) + tl.load(BIAS + h * 128 + k).to(tl.float32)
    loga = tl.load(LOG_A + h).to(tl.float32)
    if LOWER is not None:
        g = LOWER * tl.sigmoid(tl.exp(loga) * gate)
    else:
        g = -tl.exp(loga) * tl.where(gate <= 20., tl.log(1. + tl.exp(gate)), gate)
    beta = tl.sigmoid(tl.load(B + h).to(tl.float32))
    decay = exp(g)
    state = _read(C, SK, SV, U, Q, h, k, v)
    for j in range(0, pos):
        slot = (h * 16 + j) * 128
        state *= tl.load(DECAYS + slot + k)[None, :]
        state = tl.fma(tl.load(DELTAS + slot + v)[:, None], tl.load(KEYS + slot + k)[None, :], state)
    state *= decay[None, :]
    residual = (val - _native_dot(state, tl.broadcast_to(key[None, :], (128, 128)), 128)) * beta
    state = tl.fma(residual[:, None], key[None, :], state)
    readout = _native_dot(state, tl.broadcast_to(query[None, :], (128, 128)), 128)
    tl.store(OUT + h * 128 + v, readout)
    if DEBUG:
        tl.store(TRACE + (h * 128 + v[:, None]) * 128 + k[None, :], state)
    if pos == 15:
        _write(state, C, SK, SV, U, Q, START, h, k, v, 1)
    else:
        slot = (h * 16 + pos) * 128
        tl.store(KEYS + slot + k, key)
        tl.store(DELTAS + slot + v, residual)
        tl.store(DECAYS + slot + k, decay)
