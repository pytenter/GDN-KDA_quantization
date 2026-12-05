"""W16 stores an INT8 base plus at most 15 exact FP32 recurrent updates."""
import torch
import triton
import triton.language as tl


class Window:
    def __init__(self, heads, device, vector_decay, oracle=False, width=16):
        if width not in (1, 16):
            raise ValueError(width)
        self.width, self.oracle = width, oracle
        def fp32(*shape):
            return torch.zeros(shape, device=device, dtype=torch.float32)
        self.keys = fp32(heads, width, 128)
        self.deltas = fp32(heads, width, 128)
        self.decays = fp32(heads, width, 128 if vector_decay else 1)
        self.clock = torch.zeros(1, device=device, dtype=torch.int32)
        # No dense recurrent copy in production. Only the independent test oracle owns one.
        self.dense = fp32(heads, 128, 128) if oracle else None

    def reset(self):
        self.clock.zero_()
        for tensor in (self.keys, self.deltas, self.decays):
            tensor.zero_()
        if self.dense is not None:
            self.dense.zero_()

    def inputs(self):
        return (self.keys, self.deltas, self.decays, self.clock,
                self.dense if self.oracle else self.clock)

    def memory(self):
        return {k: {"shape": list(t.shape), "dtype": str(t.dtype),
                    "bytes": t.untyped_storage().nbytes()}
                for k, t in vars(self).items() if isinstance(t, torch.Tensor)}


@triton.jit
def materialize(LO, SCALES, KEYS, DELTAS, DECAYS, DENSE, h, k, v, pos,
                KDA: tl.constexpr, WIDTH: tl.constexpr, ORACLE: tl.constexpr):
    physical = (h * 128 + v[:, None]) * 128 + k[None, :]
    if KDA:
        offsets = (h * 128 + k[None, :]) * 128 + v[:, None]
        scale = tl.load(SCALES + h * 128 + k)[None, :]
    else:
        offsets = physical
        scale = tl.load(SCALES + h * 128 + v)[:, None]
    state = tl.load(LO + offsets).to(tl.float32) * scale
    if ORACLE:
        if pos != 0:
            state = tl.load(DENSE + physical)
    else:
        for j in range(0, pos):
            slot = (h * WIDTH + j) * 128
            key = tl.load(KEYS + slot + k)
            residual = tl.load(DELTAS + slot + v)
            if KDA:
                state = state * tl.load(DECAYS + slot + k)[None, :]
            else:
                state = state * tl.load(DECAYS + h * WIDTH + j)
            state = tl.fma(residual[:, None], key[None, :], state)
    return state


@triton.jit
def finish(LO, SCALES, KEYS, DELTAS, DECAYS, DENSE, state, key, residual, decay,
           h, k, v, pos, tile, KDA: tl.constexpr, WIDTH: tl.constexpr, ORACLE: tl.constexpr):
    if pos == WIDTH - 1:
        if KDA:
            scale = tl.maximum(tl.max(tl.abs(state), 0), 1e-12) * (1. / 127.)
            tl.store(SCALES + h * 128 + k, scale)
            divisor = scale[None, :]
            offsets = (h * 128 + k[None, :]) * 128 + v[:, None]
        else:
            scale = tl.maximum(tl.max(tl.abs(state), 1), 1e-12) * (1. / 127.)
            tl.store(SCALES + h * 128 + v, scale)
            divisor = scale[:, None]
            offsets = (h * 128 + v[:, None]) * 128 + k[None, :]
        rounded = tl.inline_asm_elementwise("cvt.rni.s32.f32 $0, $1;", constraints="=r,f",
                    args=[tl.div_rn(state, divisor)], dtype=tl.int32, is_pure=True, pack=1)
        tl.store(LO + offsets, tl.minimum(127, tl.maximum(-127, rounded)))
    else:
        if ORACLE:
            tl.store(DENSE + (h * 128 + v[:, None]) * 128 + k[None, :], state)
        else:
            slot = (h * WIDTH + pos) * 128
            if tile == 0:
                tl.store(KEYS + slot + k, key)
                if KDA:
                    tl.store(DECAYS + slot + k, decay)
                else:
                    tl.store(DECAYS + h * WIDTH + pos, decay)
            tl.store(DELTAS + slot + v, residual)
