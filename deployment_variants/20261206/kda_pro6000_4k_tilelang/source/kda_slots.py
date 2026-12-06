"""Slot-addressed form of the admitted Ling LeapQuant W16 checkpoint."""
import torch
import triton
import triton.language as tl

from gdn_math import _read, _write
from gdn_slots import Store, _increment
from kda_readout_math import decode_inputs, step_readout
from kda_reference_math import _native_dot


@triton.jit
def _step_slot(QKV, A, B, LOG_A, BIAS, C, SK, SV, U, Q, START, KEYS, DELTAS, DECAYS,
               CLOCK, SLOTS, OUT, H: tl.constexpr, HQ: tl.constexpr,
               LOWER: tl.constexpr, Q_SCALE: tl.constexpr, READOUT: tl.constexpr = 0,
               BOUNDARY_ONLY: tl.constexpr = False):
    head = tl.program_id(0)
    row = tl.program_id(1)
    slot = tl.load(SLOTS + row).to(tl.int32)
    k, v = tl.arange(0, 128), tl.arange(0, 128)
    position = tl.load(CLOCK + tl.maximum(slot, 0)) % 16
    if slot < 0:
        tl.store(OUT + (row * H + head) * 128 + v, 0)
    elif not BOUNDARY_ONLY or position == 15:
        checkpoint = slot * H + head
        key, query, val, decay, beta = decode_inputs(QKV, A, B, LOG_A, BIAS, row, head, k, v, H, HQ, LOWER, Q_SCALE)
        if READOUT != 0 and position != 15:
            residual, output = step_readout(C, SK, SV, U, Q, KEYS, DELTAS, DECAYS, checkpoint, position,
                                            k, v, key, query, val, decay, beta, READOUT == 2)
        else:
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
            if position == 15:
                _write(state, C, SK, SV, U, Q, START, checkpoint, k, v, 1)
        tl.store(OUT + (row * H + head) * 128 + v, output)
        if position != 15:
            record = (checkpoint * 16 + position) * 128
            tl.store(KEYS + record + k, key)
            tl.store(DELTAS + record + v, residual)
            tl.store(DECAYS + record + k, decay)


class KdaStore(Store):
    def __init__(self, slots, heads, device="cuda", readout="dense"):
        super().__init__(slots, heads, device)
        self.decays = torch.zeros((slots, heads, 16, 128), device=device, dtype=torch.float32)
        self.readout = {"dense": 0, "direct": 1, "mma": 2, "tilelang": 0}[readout]
        self.tilelang = readout == "tilelang"

    def step(self, kw, slots):
        qkv, a, b = (kw[name].contiguous() for name in ("mixed_qkv", "a", "b"))
        rows, heads = slots.numel(), self.heads
        query_heads, remainder = divmod(qkv.shape[-1] - heads * 128, 256)
        assert qkv.shape[0] == rows and not remainder and query_heads > 0 and heads % query_heads == 0
        assert a.numel() == rows * heads * 128 and b.numel() == rows * heads
        out = qkv.new_empty((1, rows, heads, 128))
        if self.tilelang:
            from kda_tilelang import tilelang_readout

            tilelang_readout(self, qkv, a, b, kw, slots, out, query_heads)
        _step_slot[(heads, rows)](qkv, a, b, kw["A_log"], kw["dt_bias"], *self.packed(),
                                  self.start, self.keys, self.deltas, self.decays, self.clock,
                                  slots, out, heads, query_heads, kw.get("lower_bound"),
                                  kw["scale"], self.readout, self.tilelang, num_warps=8)
        _increment[(1,)](self.clock, slots, rows, triton.next_power_of_2(rows))
        return out
