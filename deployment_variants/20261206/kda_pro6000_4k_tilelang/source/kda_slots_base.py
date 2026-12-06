"""Slot-addressed form of the admitted Ling LeapQuant W16 checkpoint."""
import torch
import triton
import triton.language as tl

from gdn_math import _read, _write
from gdn_slots import Store, _increment
from kda_reference_math import _native_dot
from sglang.kernels.ops.attention.fla.op import exp


@triton.jit
def _step_slot(QKV, A, B, LOG_A, BIAS, C, SK, SV, U, Q, START, KEYS, DELTAS, DECAYS,
               CLOCK, SLOTS, OUT, H: tl.constexpr, HQ: tl.constexpr,
               LOWER: tl.constexpr, Q_SCALE: tl.constexpr):
    head = tl.program_id(0)
    row = tl.program_id(1)
    slot = tl.load(SLOTS + row).to(tl.int32)
    k, v = tl.arange(0, 128), tl.arange(0, 128)
    if slot < 0:
        tl.store(OUT + (row * H + head) * 128 + v, 0)
    else:
        checkpoint = slot * H + head
        qhead = head // (H // HQ)
        qkv = QKV + row * (2 * HQ + H) * 128
        query = tl.load(qkv + qhead * 128 + k).to(tl.float32)
        key = tl.load(qkv + (HQ + qhead) * 128 + k).to(tl.float32)
        query = query / tl.sqrt(tl.sum(_native_dot(query[None, :], query[None, :], 1), 0) + 1.e-6)
        key = key / tl.sqrt(tl.sum(_native_dot(key[None, :], key[None, :], 1), 0) + 1.e-6)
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
        decay = exp(g)
        position = tl.load(CLOCK + slot) % 16
        state = _read(C, SK, SV, U, Q, checkpoint, k, v)
        for j in range(position):
            old = (checkpoint * 16 + j) * 128
            state *= tl.load(DECAYS + old + k)[None, :]
            state = tl.fma(tl.load(DELTAS + old + v)[:, None],
                           tl.load(KEYS + old + k)[None, :], state)
        state *= decay[None, :]
        residual = (val - _native_dot(state, tl.broadcast_to(key[None, :], (128, 128)), 128)) * beta
        state = tl.fma(residual[:, None], key[None, :], state)
        output = _native_dot(state, tl.broadcast_to(query[None, :], (128, 128)), 128)
        tl.store(OUT + (row * H + head) * 128 + v, output)
        if position == 15:
            _write(state, C, SK, SV, U, Q, START, checkpoint, k, v, 1)
        else:
            record = (checkpoint * 16 + position) * 128
            tl.store(KEYS + record + k, key)
            tl.store(DELTAS + record + v, residual)
            tl.store(DECAYS + record + k, decay)


class KdaStore(Store):
    def __init__(self, slots, heads, device="cuda"):
        super().__init__(slots, heads, device)
        self.decays = torch.zeros((slots, heads, 16, 128), device=device, dtype=torch.float32)

    def step(self, kw, slots):
        qkv, a, b = (kw[name].contiguous() for name in ("mixed_qkv", "a", "b"))
        rows, heads = slots.numel(), self.heads
        query_heads, remainder = divmod(qkv.shape[-1] - heads * 128, 256)
        assert qkv.shape[0] == rows and not remainder and query_heads > 0 and heads % query_heads == 0
        assert a.numel() == rows * heads * 128 and b.numel() == rows * heads
        out = qkv.new_empty((1, rows, heads, 128))
        _step_slot[(heads, rows)](qkv, a, b, kw["A_log"], kw["dt_bias"], *self.packed(),
                                  self.start, self.keys, self.deltas, self.decays, self.clock,
                                  slots, out, heads, query_heads, kw.get("lower_bound"),
                                  kw["scale"], num_warps=8)
        _increment[(1,)](self.clock, slots, rows, triton.next_power_of_2(rows))
        return out
