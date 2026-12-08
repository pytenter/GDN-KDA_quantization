"""Read [V,K] W16 checkpoints without expanding the recurrent state."""
import triton
import triton.language as tl

from kda_reference_math import _native_dot
from sglang.kernels.ops.attention.fla.op import exp


@triton.jit
def decode_inputs(QKV, A, B, LOG_A, BIAS, row, head, k, v,
                  H: tl.constexpr, HQ: tl.constexpr, LOWER: tl.constexpr, Q_SCALE: tl.constexpr):
    qhead = head // (H // HQ)
    qkv = QKV + row * (2 * HQ + H) * 128
    query = tl.load(qkv + qhead * 128 + k).to(tl.float32)
    key = tl.load(qkv + (HQ + qhead) * 128 + k).to(tl.float32)
    query /= tl.sqrt(tl.sum(_native_dot(query[None, :], query[None, :], 1), 0) + 1.e-6)
    key /= tl.sqrt(tl.sum(_native_dot(key[None, :], key[None, :], 1), 0) + 1.e-6)
    query *= Q_SCALE
    val = tl.load(qkv + (2 * HQ + head) * 128 + v).to(tl.float32)
    gate = tl.load(A + (row * H + head) * 128 + k).to(tl.float32)
    gate += tl.load(BIAS + head * 128 + k).to(tl.float32)
    loga = tl.load(LOG_A + head).to(tl.float32)
    if LOWER is not None:
        g = LOWER * tl.sigmoid(tl.exp(loga) * gate)
    else:
        g = -tl.exp(loga) * tl.where(gate <= 20., tl.log(1. + tl.exp(gate)), gate)
    beta = tl.sigmoid(tl.load(B + row * H + head).to(tl.float32))
    return key, query, val, exp(g), beta


@triton.jit
def _product(left, right):
    return left * right


@triton.jit
def history_vectors(KEYS, DELTAS, DECAYS, head, position, k, v, key, query, decay):
    read_key = tl.full((128,), 0., tl.float32)
    read_query = tl.full((128,), 0., tl.float32)
    checkpoint_decay = decay
    if position > 0:
        step = tl.arange(0, 16)
        record = (head * 16 + step[:, None]) * 128
        # Record j was inserted after decay j. It sees only later gates and the current one.
        following = tl.load(DECAYS + record + 128 + k[None, :],
                            mask=step[:, None] + 1 < position, other=1.)
        suffix = tl.associative_scan(following, 0, _product, reverse=True) * decay[None, :]
        history_key = tl.load(KEYS + record + k[None, :], mask=step[:, None] < position, other=0.)
        weighted_key = history_key * suffix
        coeff_key = tl.sum(weighted_key * key[None, :], axis=1)
        coeff_query = tl.sum(weighted_key * query[None, :], axis=1)
        delta = tl.load(DELTAS + record + v[None, :], mask=step[:, None] < position, other=0.)
        read_key = tl.sum(delta * coeff_key[:, None], axis=0)
        read_query = tl.sum(delta * coeff_query[:, None], axis=0)
        oldest = tl.load(DECAYS + head * 16 * 128 + k)
        checkpoint_decay = tl.sum(tl.where(step[:, None] == 0, suffix, 0.), axis=0) * oldest
    return read_key, read_query, checkpoint_decay


@triton.jit
def paired_mma_operands(scaled_key, scaled_query):
    # Use the GDN kernel's scaled high/low decomposition. INT8 converts to FP16 exactly.
    max_operand = tl.maximum(tl.max(tl.maximum(tl.abs(scaled_key), tl.abs(scaled_query)), axis=0), 1.e-30)
    key, query = scaled_key / max_operand, scaled_query / max_operand
    hi_key, hi_query = key.to(tl.float16), query.to(tl.float16)
    lo_key = (key - hi_key.to(tl.float32)).to(tl.float16)
    lo_query = (query - hi_query.to(tl.float32)).to(tl.float16)
    column = tl.arange(0, 16)
    operands = tl.where(column[None, :] == 0, hi_key[:, None],
               tl.where(column[None, :] == 1, hi_query[:, None],
               tl.where(column[None, :] == 2, lo_key[:, None],
               tl.where(column[None, :] == 3, lo_query[:, None], 0.)))).to(tl.float16)
    return operands, max_operand


@triton.jit
def add_compensators(U, Q, head, k, v, key, query, read_key, read_query):
    for r in tl.static_range(4):
        u = tl.load(U + (head * 4 + r) * 128 + k).to(tl.float32)
        q = tl.load(Q + (head * 4 + r) * 128 + v).to(tl.float32)
        read_key = tl.fma(q, tl.sum(u * key, axis=0), read_key)
        read_query = tl.fma(q, tl.sum(u * query, axis=0), read_query)
    return read_key, read_query


@triton.jit
def checkpoint_vectors(C, SK, SV, U, Q, head, k, v, key, query, MMA: tl.constexpr):
    sk = tl.load(SK + head * 128 + k)
    sv = tl.load(SV + head * 128 + v)
    codes = tl.load(C + (head * 128 + v[:, None]) * 128 + k[None, :])
    scaled_key, scaled_query = sk * key, sk * query
    if MMA:
        operands, max_operand = paired_mma_operands(scaled_key, scaled_query)
        projections = tl.dot(codes.to(tl.float16), operands, out_dtype=tl.float32)
        column = tl.arange(0, 16)
        read_key = tl.sum(tl.where((column[None, :] == 0) | (column[None, :] == 2), projections, 0.), axis=1)
        read_query = tl.sum(tl.where((column[None, :] == 1) | (column[None, :] == 3), projections, 0.), axis=1)
        scale = sv * (max_operand * (1. / 127.))
    else:
        residual = codes.to(tl.float32)
        read_key = tl.sum(residual * scaled_key[None, :], axis=1)
        read_query = tl.sum(residual * scaled_query[None, :], axis=1)
        scale = sv * (1. / 127.)
    return add_compensators(U, Q, head, k, v, key, query, read_key * scale, read_query * scale)


@triton.jit
def step_readout(C, SK, SV, U, Q, KEYS, DELTAS, DECAYS, head, position,
                 k, v, key, query, val, decay, beta, MMA: tl.constexpr):
    history_key, history_query, from_checkpoint = history_vectors(
        KEYS, DELTAS, DECAYS, head, position, k, v, key, query, decay)
    read_key, read_query = checkpoint_vectors(
        C, SK, SV, U, Q, head, k, v, from_checkpoint * key, from_checkpoint * query, MMA)
    delta = (val - (read_key + history_key)) * beta
    key_query = tl.sum(_native_dot(key[None, :], query[None, :], 1), axis=0)
    output = tl.fma(delta, key_query, read_query + history_query)
    return delta, output
