"""GDN scalar decay over the same physical LeapQuant checkpoint as KDA."""
import triton
import triton.language as tl

from leap_codec import Checkpoint, _read, _write
from window_kernel import Window


@triton.jit
def _step(QKV, A, B, LOG_A, BIAS, C, SK, SV, U, Q, START, KEYS, DELTAS, DECAYS,
          CLOCK, OUT, H: tl.constexpr, HQ: tl.constexpr):
    h = tl.program_id(0)
    k, v = tl.arange(0, 128), tl.arange(0, 128)
    position = tl.load(CLOCK) % 16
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

    state = _read(C, SK, SV, U, Q, h, k, v)
    for j in range(0, position):
        slot = h * 16 + j
        state *= tl.load(DECAYS + slot)
        delta = tl.load(DELTAS + slot * 128 + v)
        old_key = tl.load(KEYS + slot * 128 + k)
        state = tl.fma(delta[:, None], old_key[None, :], state)
    state *= decay
    delta = (value - tl.sum(state * key[None, :], 1)) * beta
    state = tl.fma(delta[:, None], key[None, :], state)
    tl.store(OUT + h * 128 + v, tl.sum(state * query[None, :], 1))
    if position == 15:
        _write(state, C, SK, SV, U, Q, START, h, k, v, 1)
    else:
        slot = h * 16 + position
        tl.store(KEYS + slot * 128 + k, key)
        tl.store(DELTAS + slot * 128 + v, delta)
        tl.store(DECAYS + slot, decay)


class GdnCheckpoint(Checkpoint):
    def __init__(self, heads, device):
        super().__init__(heads, device)
        self.window = Window(heads, device, False)

    def decode(self, kw):
        qkv = kw["mixed_qkv"]
        heads = self.heads
        query_heads, rest = divmod(qkv.shape[1] - heads * 128, 256)
        assert qkv.shape[0] == 1 and not rest and query_heads > 0 and heads % query_heads == 0
        out = qkv.new_empty((1, 1, heads, 128))
        w = self.window
        _step[(heads,)](qkv, kw["a"], kw["b"], kw["A_log"], kw["dt_bias"], *self.fields(),
                        self.start, w.keys, w.deltas, w.decays, w.clock, out, heads, query_heads,
                        num_warps=8)
        w.clock.add_(1)
        return out
