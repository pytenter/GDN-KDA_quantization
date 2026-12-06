from functools import lru_cache

import torch

import triton

import triton.language as tl

# Source SHA-256 e4929f8ece9eaafb39ba3e4953af3b235015aeaf028a1c382438847720af4fed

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

@lru_cache(maxsize=None)
def fixed_start(device):
    return torch.randn(128, 4, dtype=torch.float32, device="cpu",
                       generator=torch.Generator(device="cpu").manual_seed(0)).to(device)

# Source SHA-256 8c677f82ec3bd6af7bb9fd91c5056a7b6d1a2b75f2cdb32edd07fa3e7e9f9c42

@triton.jit
def _step_slots(QKV, A, B, LOG_A, BIAS, C, SK, SV, U, Q, START, KEYS, DELTAS, DECAYS,
          CLOCK, SLOTS, OUT, H: tl.constexpr, HQ: tl.constexpr):
    h = tl.program_id(0)
    row = tl.program_id(1)
    n = tl.load(SLOTS + row).to(tl.int32)
    idx = tl.maximum(n, 0) * H + h
    QKV += row * (2 * HQ + H) * 128
    A += row * H
    B += row * H
    OUT += row * H * 128
    k, v = tl.arange(0, 128), tl.arange(0, 128)
    position = tl.load(CLOCK + tl.maximum(n, 0)) % 16
    q_head = h // (H // HQ)
    query = tl.load(QKV + q_head * 128 + k).to(tl.float32)
    key = tl.load(QKV + (HQ + q_head) * 128 + k).to(tl.float32)
    query /= tl.sqrt(tl.sum(query * query, 0) + 1.e-6)
    key /= tl.sqrt(tl.sum(key * key, 0) + 1.e-6)
    query *= 0.08838834764831845
    value = tl.load(QKV + (2 * HQ + h) * 128 + v).to(tl.float32)
    gate = tl.load(A + h).to(tl.float32) + tl.load(BIAS + h).to(tl.float32)
    softplus = tl.where(gate <= 20., tl.log(1. + tl.exp(gate)), gate)
    decay = tl.exp(-tl.exp(tl.load(LOG_A + h).to(tl.float32)) * softplus)
    beta = tl.sigmoid(tl.load(B + h).to(tl.float32)).to(B.dtype.element_ty).to(tl.float32)

    state = _read(C, SK, SV, U, Q, idx, k, v)
    for j in range(0, position):
        slot = idx * 16 + j
        state *= tl.load(DECAYS + slot)
        delta = tl.load(DELTAS + slot * 128 + v)
        old_key = tl.load(KEYS + slot * 128 + k)
        state = tl.fma(delta[:, None], old_key[None, :], state)
    state *= decay
    delta = (value - tl.sum(state * key[None, :], 1)) * beta
    state = tl.fma(delta[:, None], key[None, :], state)
    tl.store(OUT + h * 128 + v, tl.sum(state * query[None, :], 1))
    if n >= 0:
        if position == 15:
            _write(state, C, SK, SV, U, Q, START, idx, k, v, 1)
        else:
            slot = idx * 16 + position
            tl.store(KEYS + slot * 128 + k, key)
            tl.store(DELTAS + slot * 128 + v, delta)
            tl.store(DECAYS + slot, decay)
