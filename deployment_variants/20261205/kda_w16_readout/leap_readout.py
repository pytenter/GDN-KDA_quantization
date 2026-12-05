"""SM89 ordinary KDA readout for the archived physical LeapQuant checkpoint."""

import torch
import triton
import triton.language as tl

from kda_fast_state import _native_dot
from leap_codec import Checkpoint, _read, _step as _dense_step
from sglang.kernels.ops.attention.fla.op import exp


@triton.jit
def _inputs(QKV, A, B, LOG_A, BIAS, h, k, v, H: tl.constexpr, HQ: tl.constexpr,
            LOWER: tl.constexpr, Q_SCALE: tl.constexpr):
    qhead = h // (H // HQ)
    query = tl.load(QKV + qhead * 128 + k).to(tl.float32)
    key = tl.load(QKV + (HQ + qhead) * 128 + k).to(tl.float32)
    query = query / tl.sqrt(tl.sum(_native_dot(query[None, :], query[None, :], 1), 0) + 1.e-6)
    key = key / tl.sqrt(tl.sum(_native_dot(key[None, :], key[None, :], 1), 0) + 1.e-6)
    query *= Q_SCALE
    value = tl.load(QKV + (2 * HQ + h) * 128 + v).to(tl.float32)
    gate = tl.load(A + h * 128 + k).to(tl.float32) + tl.load(BIAS + h * 128 + k).to(tl.float32)
    loga = tl.load(LOG_A + h).to(tl.float32)
    if LOWER is not None:
        g = LOWER * tl.sigmoid(tl.exp(loga) * gate)
    else:
        g = -tl.exp(loga) * tl.where(gate <= 20., tl.log(1. + tl.exp(gate)), gate)
    return key, query, value, exp(g), tl.sigmoid(tl.load(B + h).to(tl.float32))


@triton.jit
def _multiply(left, right):
    return left * right


@triton.jit
def _checkpoint_pair(C, SK, SV, U, Q, h, k, v, key, query):
    sk = tl.load(SK + h * 128 + k)
    sv = tl.load(SV + h * 128 + v)
    offset = (h * 128 + v[:, None]) * 128 + k[None, :]
    residual = tl.load(C + offset).to(tl.float32)
    factor = sv * (1. / 127.)
    mk = tl.sum(residual * (sk * key)[None, :], 1) * factor
    mq = tl.sum(residual * (sk * query)[None, :], 1) * factor
    for r in tl.static_range(4):
        u = tl.load(U + (h * 4 + r) * 128 + k).to(tl.float32)
        q = tl.load(Q + (h * 4 + r) * 128 + v).to(tl.float32)
        mk = tl.fma(q, tl.sum(u * key, 0), mk)
        mq = tl.fma(q, tl.sum(u * query, 0), mq)
    return mk, mq


@triton.jit
def _history_pair(KEYS, DELTAS, DECAYS, h, k, v, pos, key, query, decay):
    # Prefix the reversed scan with the current decay. History row j has
    # already received decay_j at write time and sees only subsequent decays.
    j = tl.arange(0, 16)
    base = (h * 16 + j[:, None]) * 128
    later = tl.load(DECAYS + base + 128 + k[None, :],
                    mask=(j[:, None] + 1 < pos), other=1.)
    suffix = tl.associative_scan(later, 0, _multiply, reverse=True) * decay[None, :]
    hist_key = tl.load(KEYS + base + k[None, :], mask=j[:, None] < pos, other=0.)
    weighted_key = hist_key * suffix
    coeff_k = tl.sum(weighted_key * key[None, :], 1)
    coeff_q = tl.sum(weighted_key * query[None, :], 1)
    deltas = tl.load(DELTAS + base + v[None, :], mask=j[:, None] < pos, other=0.)
    hist_k = tl.sum(deltas * coeff_k[:, None], 0)
    hist_q = tl.sum(deltas * coeff_q[:, None], 0)
    oldest = tl.load(DECAYS + h * 16 * 128 + k, mask=pos > 0, other=1.)
    # Only row zero is needed. Other rows contribute exact zero.
    first = tl.sum(tl.where(j[:, None] == 0, suffix, 0.), 0)
    return hist_k, hist_q, first * oldest


@triton.jit
def _direct_step(QKV, A, B, LOG_A, BIAS, C, SK, SV, U, Q, START,
                 KEYS, DELTAS, DECAYS, CLOCK, OUT, DEBUG_OUT,
                 H: tl.constexpr, HQ: tl.constexpr, LOWER: tl.constexpr,
                 Q_SCALE: tl.constexpr, DEBUG: tl.constexpr):
    pos = tl.load(CLOCK) % 16
    if pos == 15:
        # Execute the original step, including the rank fit and packing.
        _dense_step(QKV, A, B, LOG_A, BIAS, C, SK, SV, U, Q, START,
                    KEYS, DELTAS, DECAYS, CLOCK, OUT, DEBUG_OUT,
                    H, HQ, LOWER, Q_SCALE, DEBUG)
    else:
        h = tl.program_id(0)
        k, v = tl.arange(0, 128), tl.arange(0, 128)
        key, query, val, decay, beta = _inputs(QKV, A, B, LOG_A, BIAS, h, k, v,
                                               H, HQ, LOWER, Q_SCALE)
        if pos > 0:
            hist_k, hist_q, cumulative = _history_pair(
                KEYS, DELTAS, DECAYS, h, k, v, pos, key, query, decay)
        else:
            hist_k = tl.full((128,), 0., tl.float32)
            hist_q = tl.full((128,), 0., tl.float32)
            cumulative = decay
        mk, mq = _checkpoint_pair(C, SK, SV, U, Q, h, k, v,
                                  cumulative * key, cumulative * query)
        correction = (val - (mk + hist_k)) * beta
        kq = tl.sum(_native_dot(key[None, :], query[None, :], 1), 0)
        tl.store(OUT + h * 128 + v, tl.fma(correction, kq, mq + hist_q))
        slot = (h * 16 + pos) * 128
        tl.store(KEYS + slot + k, key)
        tl.store(DELTAS + slot + v, correction)
        tl.store(DECAYS + slot + k, decay)
        if DEBUG:
            # Audit the updated state from the records written by this path.
            state = _read(C, SK, SV, U, Q, h, k, v)
            for j in range(0, pos):
                offset = (h * 16 + j) * 128
                state *= tl.load(DECAYS + offset + k)[None, :]
                state = tl.fma(tl.load(DELTAS + offset + v)[:, None],
                               tl.load(KEYS + offset + k)[None, :], state)
            state = tl.fma(correction[:, None], key[None, :], state * decay[None, :])
            tl.store(DEBUG_OUT + (h * 128 + v[:, None]) * 128 + k[None, :], state)


@triton.jit
def _packed_state(C, SK, SV, U, Q, STATE):
    h = tl.program_id(0)
    k, v = tl.arange(0, 128), tl.arange(0, 128)
    tl.store(STATE + (h * 128 + v[:, None]) * 128 + k[None, :],
             _read(C, SK, SV, U, Q, h, k, v))


@triton.jit
def _dense_correction(QKV, A, B, LOG_A, BIAS, C, SK, SV, U, Q,
                      KEYS, DELTAS, DECAYS, CLOCK, CORRECTION,
                      H: tl.constexpr, HQ: tl.constexpr, LOWER: tl.constexpr,
                      Q_SCALE: tl.constexpr):
    # Qualification-only observation of the exact dense correction before
    # a boundary packs its state and drops the current window record.
    h = tl.program_id(0)
    k, v = tl.arange(0, 128), tl.arange(0, 128)
    key, _, value, decay, beta = _inputs(QKV, A, B, LOG_A, BIAS, h, k, v,
                                         H, HQ, LOWER, Q_SCALE)
    state = _read(C, SK, SV, U, Q, h, k, v)
    for j in range(0, tl.load(CLOCK) % 16):
        slot = (h * 16 + j) * 128
        state *= tl.load(DECAYS + slot + k)[None, :]
        state = tl.fma(tl.load(DELTAS + slot + v)[:, None],
                       tl.load(KEYS + slot + k)[None, :], state)
    state *= decay[None, :]
    mk = _native_dot(state, tl.broadcast_to(key[None, :], (128, 128)), 128)
    tl.store(CORRECTION + h * 128 + v, (value - mk) * beta)


def packed_state(codec):
    state = torch.empty_like(codec.codes, dtype=torch.float32)
    _packed_state[(codec.heads,)](*codec.fields(), state, num_warps=8)
    return state


def dense_correction(codec, kw):
    qkv = kw["mixed_qkv"]
    hq = (qkv.shape[1] - codec.heads * 128) // 256
    correction = torch.empty((codec.heads, 128), device=qkv.device, dtype=torch.float32)
    w = codec.window
    _dense_correction[(codec.heads,)](qkv, kw["a"], kw["b"], kw["A_log"], kw["dt_bias"],
        *codec.fields(), w.keys, w.deltas, w.decays, w.clock, correction, codec.heads,
        hq, kw.get("lower_bound"), kw["scale"], num_warps=8)
    return correction


class ReadoutCheckpoint(Checkpoint):
    """Decode with direct reads in ordinary steps and the archived boundary."""

    def decode(self, kw, trace=False):
        qkv = kw["mixed_qkv"]
        hq, rem = divmod(qkv.shape[1] - self.heads * 128, 256)
        assert qkv.shape[0] == 1 and not rem and hq > 0 and self.heads % hq == 0
        out = qkv.new_empty((1, 1, self.heads, 128))
        state = torch.empty_like(self.codes, dtype=torch.float32) if trace else out
        w = self.window
        _direct_step[(self.heads,)](qkv, kw["a"], kw["b"], kw["A_log"], kw["dt_bias"],
            *self.fields(), self.start, w.keys, w.deltas, w.decays, w.clock, out, state,
            self.heads, hq, kw.get("lower_bound"), kw["scale"], trace, num_warps=8)
        w.clock.add_(1)
        return (out, state) if trace else out
