"""Batch-one Ling KDA decode. A CTA owns all 128 V values and all K rows of one head."""
import torch
import triton
import triton.language as tl
from sglang.kernels.ops.attention.fla.op import exp
from sglang.srt.batch_invariant_ops.batch_invariant_ops import is_batch_invariant_mode_enabled

from ling_bench import RequestBank


@triton.jit
def _hadamard(x, v):
    # SGLang deterministic inference registers its own FP32 mm. With the
    # pinned IEEE setting the positive-normalized Sylvester matrix and its
    # transpose both accumulate ascending input channels with FP32 FMA.
    parity = tl.inline_asm_elementwise("popc.b32 $0, $1;", constraints="=r,r",
        args=[v[:, None] & v[None, :]], dtype=tl.int32, is_pure=True, pack=1)
    coefficients = tl.where((parity & 1) == 0, 0.08838834764831845, -0.08838834764831845)
    # Triton's dot accepts a minimum of sixteen rows. These rows represent
    # one register vector. No padded matrix is stored in device memory.
    transformed = tl.dot(tl.broadcast_to(x[None, :], (16, 128)), coefficients, input_precision="ieee")
    return tl.sum(tl.where(tl.arange(0, 16)[:, None] == 0, transformed, 0.), 0)


@triton.jit
def _native_dot(x, y, ROWS: tl.constexpr):
    # The batch-one SGLang kernel assigns four consecutive K elements to a
    # lane. Preserve its FP32 FMA order and warp reduction across those lanes.
    xe, xo = tl.split(tl.reshape(x, (ROWS, 64, 2)))
    ye, yo = tl.split(tl.reshape(y, (ROWS, 64, 2)))
    x0, x2 = tl.split(tl.reshape(xe, (ROWS, 32, 2)))
    x1, x3 = tl.split(tl.reshape(xo, (ROWS, 32, 2)))
    y0, y2 = tl.split(tl.reshape(ye, (ROWS, 32, 2)))
    y1, y3 = tl.split(tl.reshape(yo, (ROWS, 32, 2)))
    acc = tl.fma(x0, y0, x1 * y1)
    acc = tl.fma(x2, y2, acc)
    acc = tl.fma(x3, y3, acc)
    lane = tl.arange(0, 32)
    for i in tl.static_range(5):
        peer = tl.broadcast_to((lane ^ (16 >> i))[None, :], (ROWS, 32))
        acc += tl.gather(acc, peer, 1)
    return tl.sum(tl.where(lane[None, :] == 0, acc, 0.), 1)


@triton.jit
def _decode(QKV, A, B, LOG_A, BIAS, HI, LOW, SCALES, MAP, SR, PERM, OUT, TRACE,
            H: tl.constexpr, HQ: tl.constexpr, N: tl.constexpr, BASIS: tl.constexpr,
            GROUP: tl.constexpr, LOWER: tl.constexpr, Q_SCALE: tl.constexpr, DEBUG: tl.constexpr):
    head = tl.program_id(0)
    k = tl.arange(0, 128)
    v = tl.arange(0, 128)
    qhead = head // (H // HQ)
    q = tl.load(QKV + qhead * 128 + k).to(tl.float32)
    key = tl.load(QKV + (HQ + qhead) * 128 + k).to(tl.float32)
    q = q / tl.sqrt(tl.sum(_native_dot(q[None, :], q[None, :], 1), 0) + 1e-6)
    key = key / tl.sqrt(tl.sum(_native_dot(key[None, :], key[None, :], 1), 0) + 1e-6)
    q *= Q_SCALE

    if BASIS == "SR":
        orig = tl.load(PERM + head * 128 + v).to(tl.int32)
        factor = tl.load(SR + head * 128 + orig).to(tl.float32)
    else:
        orig = v
        factor = 1.
    val = tl.load(QKV + (2 * HQ + head) * 128 + orig).to(tl.float32)
    if BASIS == "H":
        val = _hadamard(val, v)
    elif BASIS == "SR":
        val = tl.div_rn(val, factor)
    val = val.to(QKV.dtype.element_ty).to(tl.float32)

    slot = tl.load(MAP + head * 128 + k)
    keep = slot >= 0
    highrow = head * N + tl.maximum(slot, 0)
    lowrow = head * (128 - N) + tl.maximum(-slot - 1, 0)
    highidx = highrow[None, :] * 128 + v[:, None]
    lowidx = lowrow[None, :] * 128 + v[:, None]
    if N < 128:
        code = tl.load(LOW + lowidx, mask=~keep[None, :], other=0).to(tl.float32)
        if GROUP == 128:
            oldscale = tl.load(SCALES + lowrow, mask=~keep, other=0)[None, :]
        else:
            oldscale = tl.load(SCALES + lowrow[None, :] * 4 + v[:, None] // 32,
                               mask=~keep[None, :], other=0)
        state = code * oldscale
    else:
        state = tl.full((128, 128), 0., tl.float32)
    if N:
        hi = tl.load(HI + highidx, mask=keep[None, :], other=0).to(tl.float32)
        state = tl.where(keep[None, :], hi, state)
    gate = tl.load(A + head * 128 + k).to(tl.float32) + tl.load(BIAS + head * 128 + k).to(tl.float32)
    loga = tl.load(LOG_A + head).to(tl.float32)
    if LOWER is not None:
        g = LOWER * tl.sigmoid(tl.exp(loga) * gate)
    else:
        g = -tl.exp(loga) * tl.where(gate <= 20., tl.log(1. + tl.exp(gate)), gate)
    beta = tl.sigmoid(tl.load(B + head).to(tl.float32))
    state *= exp(g)[None, :]
    residual = (val - _native_dot(state, tl.broadcast_to(key[None, :], (128, 128)), 128)) * beta
    state = tl.fma(residual[:, None], key[None, :], state)
    core = _native_dot(state, tl.broadcast_to(q[None, :], (128, 128)), 128).to(QKV.dtype.element_ty).to(tl.float32)
    if BASIS == "H":
        core = _hadamard(core, v)
    elif BASIS == "SR":
        core *= factor
    tl.store(OUT + head * 128 + orig, core)
    if DEBUG:
        tl.store(TRACE + head * 16384 + v[:, None] * 128 + k[None, :], state)
    if N:
        fp16_bits = tl.inline_asm_elementwise("cvt.rn.f16.f32 $0, $1;", constraints="=h,f", args=[state],
                                             dtype=tl.uint16, is_pure=True, pack=1)
        tl.store(HI + highidx, fp16_bits.to(tl.float16, bitcast=True), mask=keep[None, :])
    if N < 128:
        if GROUP == 128:
            scale = tl.maximum(tl.max(tl.abs(state), 0), 1e-12) * (1. / 127.)
            tl.store(SCALES + lowrow, scale, mask=~keep)
            divisor = scale[None, :]
        else:
            gr = tl.arange(0, 4)
            scale = tl.maximum(tl.max(tl.reshape(tl.abs(state), (4, 32, 128)), 1), 1e-12) * (1. / 127.)
            tl.store(SCALES + lowrow[None, :] * 4 + gr[:, None], scale, mask=~keep[None, :])
            divisor = tl.reshape(tl.broadcast_to(scale[:, None, :], (4, 32, 128)), (128, 128))
        rounded = tl.inline_asm_elementwise("cvt.rni.s32.f32 $0, $1;", constraints="=r,f",
                                            args=[tl.div_rn(state, divisor)], dtype=tl.int32,
                                            is_pure=True, pack=1)
        tl.store(LOW + lowidx, tl.minimum(127, tl.maximum(-127, rounded)), mask=~keep[None, :])


class CompactLayer:
    def __init__(self, part, basis):
        if part.layout not in ("row_r", "row_g") or part.scale_dtype != torch.float32:
            raise ValueError((part.layout, part.scale_dtype))
        self.basis = basis.name
        self.h, self.n = part.high.shape
        if self.h != 16 or not is_batch_invariant_mode_enabled():
            raise ValueError("Ling requires 16 heads and the frozen deterministic SGLang runtime")
        self.group = part.group if part.layout == "row_g" else 128
        self.mapping = torch.empty((self.h, 128), dtype=torch.int32, device=part.high.device)
        for indices, high in ((part.high, True), (part.low, False)):
            slots = torch.arange(indices.size(1), dtype=torch.int32, device=indices.device)
            self.mapping.scatter_(1, indices, (slots if high else -1-slots).expand_as(indices))
        self.scale = basis.scale.contiguous() if basis.name == "SR" else self.mapping
        self.order = basis.order.contiguous() if basis.name == "SR" else self.mapping

    def step(self, p, kw, trace=False):
        qkv, a, b = kw["mixed_qkv"], kw["a"], kw["b"]
        loga, bias = kw["A_log"], kw["dt_bias"]
        assert qkv.ndim == 2 and qkv.shape[0] == 1 and qkv.stride(-1) == 1
        assert qkv.dtype == torch.bfloat16 and (kw["num_v_heads"], kw["head_v_dim"]) == (self.h, 128)
        assert a.numel() == self.h * 128 and b.numel() == self.h and a.is_contiguous() and b.is_contiguous()
        assert loga.numel() == self.h and bias.numel() == self.h * 128 and loga.is_contiguous() and bias.is_contiguous()
        hq, rem = divmod(qkv.size(1) - self.h * 128, 256)
        assert not rem and hq > 0 and self.h % hq == 0
        out = qkv.new_empty((1, 1, self.h, 128))
        state = qkv.new_empty((self.h, 128, 128), dtype=torch.float32) if trace else out
        _decode[(self.h,)](qkv, a, b, loga, bias, p.high, p.codes, p.scale, self.mapping,
                          self.scale, self.order, out, state, self.h, hq, self.n, self.basis,
                          self.group, kw.get("lower_bound"), kw["scale"], trace, num_warps=8)
        return (out, state) if trace else out


class FusedBank(RequestBank):
    def __init__(self, model, method, fit):
        # Only immutable masks, transforms and row-to-slot maps belong to the
        # loaded model. RequestBank creates new empty numerical state on every request.
        if not hasattr(model, "kda_writeback_plans"):
            model.kda_writeback_plans = {}
        saved = model.kda_writeback_plans.get(method)
        if saved is None:
            super().__init__(model, method, fit)
            self.compact = {} if self.full else {i: CompactLayer(self.parts[i], self.basis[i]) for i in model.layers}
            model.kda_writeback_plans[method] = (fit, (self.parts, self.basis), self.compact)
        else:
            saved_fit, prepared, self.compact = saved
            assert saved_fit is fit
            super().__init__(model, method, fit, prepared=prepared)

    def hook(self, name, fn, dispatcher, kw):
        if name == "extend" or self.full:
            return super().hook(name, fn, dispatcher, kw)
        assert name == "packed_decode" and not kw["ssm_states"].numel() and kw["cache_indices"].numel() == 1
        assert all(kw.get(x) is None for x in ("replayssm_d","replayssm_k","replayssm_g","replayssm_write_pos"))
        i = self.layer
        p = self.values[i]
        result = self.compact[i].step(p, kw)
        self.reads[i] += 1
        self.writes[i] += 1
        self.calls[(name, i)] += 1
        if (i, "decode") not in self.first:
            self.first[i, "first_read"] = dict(saved=p.memory(), source="prefill")
            self.first[i, "decode"] = dict(saved=p.memory(), dispatch="kda_v_recur_pack", kernel_launches=1,
                                           shared_row_map_bytes=self.compact[i].mapping.untyped_storage().nbytes())
        return result
