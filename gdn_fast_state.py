"""Single-request GDN on 128x128 heads. Each program owns complete quantization groups."""
import torch
import triton
import triton.language as tl

from mixed import Packed, ValueBasis, pack


@triton.jit
def _hadamard(x, k):
    for level in tl.static_range(7):
        bit = 1 << level
        peer = tl.gather(x, k ^ bit, 0)
        x = tl.where((k & bit) == 0, x + peer, peer - x)
    return x * 0.08838834764831845


@triton.jit
def _step(QKV, A, B, LOG_A, BIAS, HI, LO, SCALES, MAP, SR, PERM, OUT, TRACE,
          NK: tl.constexpr, NV: tl.constexpr, N: tl.constexpr,
          LAYOUT: tl.constexpr, BASIS: tl.constexpr, BV: tl.constexpr, DEBUG: tl.constexpr):
    h = tl.program_id(0)
    k = tl.arange(0, 128)
    v = tl.program_id(1) * BV + tl.arange(0, BV)
    qhead = h // (NV // NK)
    q = tl.load(QKV + qhead * 128 + k).to(tl.float32)
    key = tl.load(QKV + (NK + qhead) * 128 + k).to(tl.float32)
    q = q / tl.sqrt(tl.sum(q * q, 0) + 1e-6)
    key = key / tl.sqrt(tl.sum(key * key, 0) + 1e-6)
    if BASIS == "H":
        q = _hadamard(q, k)
        key = _hadamard(key, k)
    q *= 0.08838834764831845
    if BASIS == "SR":
        original_v = tl.load(PERM + h * 128 + v).to(tl.int32)
        factor = tl.load(SR + h * 128 + original_v).to(tl.float32)
    else:
        original_v = v
        factor = 1.
    val = tl.load(QKV + (2 * NK + h) * 128 + original_v).to(tl.float32) / factor

    if LAYOUT == "col":
        slot = tl.load(MAP + h * 128 + v)
        keep = slot >= 0
        high_offset = (h * N + tl.maximum(slot, 0))[:, None] * 128 + k[None, :]
        low_index = h * (128 - N) + tl.maximum(-slot - 1, 0)
        low_offset = low_index[:, None] * 128 + k[None, :]
        keep2 = keep[:, None]
        scale_index = low_index
    else:
        slot = tl.load(MAP + h * 128 + k)
        keep = slot >= 0
        high_offset = (h * N + tl.maximum(slot, 0))[None, :] * 128 + v[:, None]
        low_index = h * (128 - N) + tl.maximum(-slot - 1, 0)
        low_offset = low_index[None, :] * 128 + v[:, None]
        keep2 = keep[None, :]
        if LAYOUT == "row_g":
            scale_index = low_index * 4 + tl.program_id(1)
        else:
            scale_index = h * 128 + v
    if N < 128:
        codes = tl.load(LO + low_offset, mask=~keep2, other=0).to(tl.float32)
        if LAYOUT == "row_g":
            old_scale = tl.load(SCALES + scale_index, mask=~keep, other=0)[None, :]
        elif LAYOUT == "col":
            old_scale = tl.load(SCALES + scale_index, mask=~keep, other=0)[:, None]
        else:
            old_scale = tl.load(SCALES + scale_index)[:, None]
        state = codes * old_scale
    else:
        state = tl.full((BV, 128), 0., tl.float32)
    if N:
        high = tl.load(HI + high_offset, mask=keep2, other=0).to(tl.float32)
        state = tl.where(keep2, high, state)

    x = tl.load(A + h).to(tl.float32) + tl.load(BIAS + h).to(tl.float32)
    softplus = tl.where(x <= 20., tl.log(1. + tl.exp(x)), x)
    decay = tl.exp(-tl.exp(tl.load(LOG_A + h).to(tl.float32)) * softplus)
    beta = tl.sigmoid(tl.load(B + h).to(tl.float32)).to(B.dtype.element_ty).to(tl.float32)
    state *= decay
    error = (val - tl.sum(state * key[None, :], 1)) * beta
    state += error[:, None] * key[None, :]
    out = tl.sum(state * q[None, :], 1) * factor
    tl.store(OUT + h * 128 + original_v, out)
    if DEBUG:
        tl.store(TRACE + (h * 128 + v[:, None]) * 128 + k[None, :], state)

    if N:
        tl.store(HI + high_offset, state, mask=keep2)
    if N < 128:
        low_abs = tl.where(keep2, 0., tl.abs(state))
        if LAYOUT == "row_g":
            scale = tl.maximum(tl.max(low_abs, 0), 1e-12) * (1. / 127.)
            tl.store(SCALES + scale_index, scale, mask=~keep)
            divisor = scale[None, :]
        else:
            scale = tl.maximum(tl.max(low_abs, 1), 1e-12) * (1. / 127.)
            if LAYOUT == "col":
                tl.store(SCALES + scale_index, scale, mask=~keep)
            else:
                tl.store(SCALES + scale_index, scale)
            divisor = scale[:, None]
        rounded = tl.inline_asm_elementwise("cvt.rni.s32.f32 $0, $1;", constraints="=r,f",
                                            args=[tl.div_rn(state, divisor)], dtype=tl.int32,
                                            is_pure=True, pack=1)
        tl.store(LO + low_offset, tl.minimum(127, tl.maximum(-127, rounded)), mask=~keep2)


class LayerState:
    """Weights and index maps are shared. Only 'packed' is the live numerical request state."""
    def __init__(self, part, basis, hadamard, sr=None):
        self.part = part
        self.basis = basis
        self.hadamard = hadamard
        self.heads, self.count = part.high.shape
        assert part.layout in ("col", "row_c", "row_g") and part.scale_dtype == torch.float32
        self.mapping = torch.empty((self.heads, 128), dtype=torch.int32, device=part.high.device)
        for index, is_high in [(part.high, True), (part.low, False)]:
            ids = torch.arange(index.shape[1], dtype=torch.int32, device=index.device)
            self.mapping.scatter_(1, index, (ids if is_high else -1 - ids).expand_as(index))
        self.sr = ValueBasis("SR", scale=sr[0].to(part.high.device).contiguous(),
                             order=sr[1].to(part.high.device).contiguous()) if sr is not None else None
        self.packed = None

    def prefill(self, native_vk):
        # One native unquantized chunk, with zero initial state. At its only write,
        # H^T S (or S times the value transform) is exactly the rotated state.
        assert self.packed is None and native_vk.dtype == torch.float32
        assert native_vk.shape == (1, self.heads, 128, 128)
        logical = native_vk[0].transpose(-1, -2)
        if self.basis == "H":
            logical = self.hadamard.T @ logical
        elif self.basis == "SR":
            logical = self.sr.state(logical)
        self.packed = pack(logical, self.part)

    def decode(self, qkv, a, b, log_a, bias, trace=False):
        assert qkv.shape[0] == 1 and qkv.stride(-1) == 1
        assert a.shape[-1] == b.shape[-1] == self.heads and a.stride(-1) == b.stride(-1) == 1
        assert log_a.numel() == bias.numel() == self.heads and log_a.is_contiguous() and bias.is_contiguous()
        nk, rem = divmod(qkv.numel() // 128 - self.heads, 2)
        assert not rem and self.heads % nk == 0
        high, codes, scale = self.packed.high, self.packed.codes, self.packed.scale
        out = qkv.new_empty((1, 1, self.heads, 128))
        traced = qkv.new_empty((self.heads, 128, 128), dtype=torch.float32) if trace else None
        bv = 32 if self.part.layout == "row_g" else 8
        _step[(self.heads, 128 // bv)](
            qkv, a, b, log_a, bias, high, codes, scale, self.mapping,
            self.sr.scale if self.sr else self.mapping, self.sr.order if self.sr else self.mapping,
            out, traced if trace else out, nk, self.heads, self.count, self.part.layout,
            self.basis, bv, trace, num_warps=4)
        return (out, traced) if trace else out
