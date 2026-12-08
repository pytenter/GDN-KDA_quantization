"""Single-read GDN verifier for an in-window four-position candidate chain.

The operand preparation, MMA rounding and recurrence follow make_gdn_step at
LeapQuant cd137e74928ce7284aef087233a390360d3ff073 (Apache-2.0).
"""

import functools

import tilelang
import tilelang.language as T
from tilelang.layout import make_swizzled_layout


@functools.lru_cache(maxsize=None)
@tilelang.jit(pass_configs={"tl.disable_thread_storage_sync": True})
def make_fused(NS, HV, H, SS):
    """One CTA per request and value head, with a two-candidate MMA operand."""
    N, NT = T.symbolic("N"), T.symbolic("NT")
    K, V, L, R = 128, 128, 16, 4
    GQA, MIX = HV // H, 2 * H * K + HV * V
    f32, f16, bf16, i32 = "float32", "float16", "bfloat16", "int32"

    @T.prim_func
    def fused(
        Sq: T.StridedTensor((NS, HV, V, K // 4), (SS, V * K, K // 4, 1), i32),
        Skv: T.StridedTensor((NS, HV, K + V), (SS, V * K, 1), f32),
        UQ: T.StridedTensor((NS, HV, R, K + V), (2 * SS, 2 * V * K, K + V, 1), f16),
        Kbuf: T.Tensor((NS, HV, L, K), bf16),
        Ubuf: T.Tensor((NS, HV, L, V), bf16),
        Wbuf: T.Tensor((NS, HV, L), f32),
        Pbuf: T.Tensor((NS, HV, 1), f32),
        Hcnt: T.Tensor((NS, HV), i32),
        Snap: T.StridedTensor((NS, HV, L + 2), (SS, V * K, 1), f32),
        Mixed: T.Tensor((NT, MIX), bf16),
        A: T.Tensor((NT, HV), bf16),
        B: T.Tensor((NT, HV), bf16),
        ALog: T.Tensor((HV,), f32),
        Dt: T.Tensor((HV,), f32),
        Route: T.Tensor((24, N), i32),
        Out: T.Tensor((NT, HV, V), bf16),
    ):
        with T.Kernel(N, HV, threads=128) as (row, head):
            qs = T.alloc_shared((V, K // 4), i32)
            scales = T.alloc_shared((K + V,), f32)
            factors = T.alloc_shared((R, K + V), f16)
            keys = T.alloc_shared((L, K), bf16)
            updates = T.alloc_shared((L, V), bf16)
            weights = T.alloc_shared((L,), f32)
            carry = T.alloc_shared((1,), f32)
            initial_h = T.alloc_shared((1,), i32)
            ready = T.alloc_barrier([32])
            T.annotate_layout({qs: make_swizzled_layout(qs), keys: make_swizzled_layout(keys)})
            rhs = T.alloc_shared((2, 8, K + 16), f16)
            kn = T.alloc_shared((4, 160), f32)
            qn = T.alloc_shared((4, 160), f32)
            scalars = T.alloc_shared((4, 4), f32)
            projections = T.alloc_shared((2, V, 8), f32)
            dk = T.alloc_shared((L + R,), f32)
            dq = T.alloc_shared((L + R,), f32)
            t = T.get_thread_binding()
            warp = t // 32
            lane = t % 32
            slot = Route[0, row]
            if Route[3, row] != 0:
                if t < 32:
                    T.tma_copy(Sq[slot, head, :, :], qs, barrier=ready[0])
                    T.tma_copy(Skv[slot, head, :], scales, barrier=ready[0])
                    T.tma_copy(UQ[slot, head, :, :], factors, barrier=ready[0])
                    T.tma_copy(Kbuf[slot, head, :, :], keys, barrier=ready[0])
                    T.tma_copy(Ubuf[slot, head, :, :], updates, barrier=ready[0])
                    T.mbarrier_arrive(ready[0])
                T.mbarrier_wait_parity(ready[0], 0)
                if t < L:
                    weights[t] = Wbuf[slot, head, t]
                if t == 0:
                    carry[0] = Pbuf[slot, head, 0]
                    initial_h[0] = Hcnt[slot, head]

                # Each warp prepares one candidate using the author's reductions.
                pos = Route[8 + warp * 5, row]
                dst = Route[7 + warp * 5, row]
                key_head = head // GQA
                ql = T.alloc_local((4,), f32)
                kl = T.alloc_local((4,), f32)
                kf = T.alloc_local((4,), f32)
                qf = T.alloc_local((4,), f32)
                red = T.alloc_local((4,), f32)
                if dst > 0:
                    red[0] = 0.0
                    red[1] = 0.0
                    red[2] = 0.0
                    for i in T.unroll(4):
                        ql[i] = T.cast(Mixed[pos, key_head * K + lane + 32 * i], f32)
                        kl[i] = T.cast(Mixed[pos, H * K + key_head * K + lane + 32 * i], f32)
                        red[0] += ql[i] * ql[i]
                        red[1] += kl[i] * kl[i]
                        red[2] += kl[i] * ql[i]
                    inq = T.rsqrt(T.warp_reduce_sum(red[0]) + 1e-6) * (K ** -0.5)
                    ink = T.rsqrt(T.warp_reduce_sum(red[1]) + 1e-6)
                    kq = T.warp_reduce_sum(red[2]) * inq * ink
                    red[3] = 0.0
                    for i in T.unroll(4):
                        col = lane + 32 * i
                        k_norm = kl[i] * ink
                        q_norm = ql[i] * inq
                        kn[warp, (col // 16) * 20 + col % 16] = k_norm
                        qn[warp, (col // 16) * 20 + col % 16] = q_norm
                        kf[i] = k_norm * scales[col] * (1.0 / 127.0)
                        qf[i] = q_norm * scales[col] * (1.0 / 127.0)
                        red[3] = T.max(red[3], T.max(T.abs(kf[i]), T.abs(qf[i])))
                    mx = T.max(T.warp_reduce_max(red[3]), 1e-30)
                    inv = T.call_extern(f32, "__frcp_rn", mx)
                    for i in T.unroll(4):
                        col = lane + 32 * i
                        k_hi = T.cast(kf[i] * inv, f16)
                        q_hi = T.cast(qf[i] * inv, f16)
                        rhs[warp // 2, warp % 2 * 4, col] = k_hi
                        rhs[warp // 2, warp % 2 * 4 + 1, col] = q_hi
                        rhs[warp // 2, warp % 2 * 4 + 2, col] = T.cast(kf[i] * inv - T.cast(k_hi, f32), f16)
                        rhs[warp // 2, warp % 2 * 4 + 3, col] = T.cast(qf[i] * inv - T.cast(q_hi, f32), f16)
                    if lane == 0:
                        xg = T.cast(A[pos, head], f32) + Dt[head]
                        sp = T.if_then_else(xg <= 20.0, T.log(1.0 + T.exp(xg)), xg)
                        scalars[warp, 0] = mx
                        scalars[warp, 1] = kq
                        scalars[warp, 2] = T.exp(-T.exp(ALog[head]) * sp)
                        scalars[warp, 3] = T.cast(T.cast(T.sigmoid(T.cast(B[pos, head], f32)), bf16), f32)
                else:
                    for i in T.unroll(4):
                        for component in T.unroll(4):
                            rhs[warp // 2, warp % 2 * 4 + component, lane + i * 32] = T.cast(0.0, f16)
                T.sync_threads()

                # The two pairs share the same residual fragment with independent accumulators.
                afrag = T.alloc_local((4,), i32)
                bh = T.alloc_local((8,), f16)
                cfrag = T.alloc_local((16,), f32)
                for i in T.unroll(16):
                    cfrag[i] = 0.0
                for kk in T.unroll(8):
                    for pair in T.unroll(2):
                        for i in T.vectorized(4):
                            bh[pair * 4 + i] = rhs[pair, lane // 4, kk * 16 + (lane % 4) * 4 + i]
                    for mt in T.unroll(2):
                        rr = warp * 32 + mt * 16 + lane // 4
                        wa = qs[rr, kk * 4 + lane % 4] ^ T.int32(-2139062144)
                        wb = qs[rr + 8, kk * 4 + lane % 4] ^ T.int32(-2139062144)
                        magic = T.int32(0x64646464)
                        off = T.Broadcast(T.float16(1152.0), 2)
                        afrag[0] = T.reinterpret(i32, T.reinterpret("float16x2", T.call_extern(i32, "__byte_perm", wa, magic, T.int32(0x4140))) - off)
                        afrag[1] = T.reinterpret(i32, T.reinterpret("float16x2", T.call_extern(i32, "__byte_perm", wb, magic, T.int32(0x4140))) - off)
                        afrag[2] = T.reinterpret(i32, T.reinterpret("float16x2", T.call_extern(i32, "__byte_perm", wa, magic, T.int32(0x4342))) - off)
                        afrag[3] = T.reinterpret(i32, T.reinterpret("float16x2", T.call_extern(i32, "__byte_perm", wb, magic, T.int32(0x4342))) - off)
                        for pair in T.unroll(2):
                            T.ptx_mma(f32, "m16n8k16", "row", "col", "fp16", "fp16", "fp32",
                                      afrag.data, 0, bh.data, pair * 4, cfrag.data,
                                      pair * 8 + mt * 4, T.bool(False))
                for pair in T.unroll(2):
                    for mt in T.unroll(2):
                        rr = warp * 32 + mt * 16 + lane // 4
                        nn = 2 * (lane % 4)
                        projections[pair, rr, nn] = cfrag[pair * 8 + mt * 4]
                        projections[pair, rr, nn + 1] = cfrag[pair * 8 + mt * 4 + 1]
                        projections[pair, rr + 8, nn] = cfrag[pair * 8 + mt * 4 + 2]
                        projections[pair, rr + 8, nn + 1] = cfrag[pair * 8 + mt * 4 + 3]
                T.sync_threads()

                acc = T.alloc_local((8,), f32)
                pn_reg = T.alloc_local((1,), f32)
                for candidate in T.serial(4):
                    snapshot = Route[7 + candidate * 5, row]
                    if snapshot > 0:
                        pos_c = Route[8 + candidate * 5, row]
                        h = initial_h[0] + candidate
                        alpha = scalars[candidate, 2]
                        pn_reg[0] = carry[0] * alpha
                        if t < L and t < h:
                            weights[t] *= alpha
                        jr = t // 8
                        part = t % 8
                        acc[0] = 0.0
                        acc[1] = 0.0
                        for i in T.unroll(16):
                            kb = T.cast(keys[jr, part * 16 + i], f32)
                            acc[0] += kb * kn[candidate, part * 20 + i]
                            acc[1] += kb * qn[candidate, part * 20 + i]
                        for x in T.unroll(3):
                            acc[0] += T.shfl_xor(acc[0], 1 << x)
                            acc[1] += T.shfl_xor(acc[1], 1 << x)
                        if part == 0:
                            dk[jr] = acc[0]
                            dq[jr] = acc[1]
                        acc[2] = 0.0
                        acc[3] = 0.0
                        for i in T.unroll(4):
                            uf = T.cast(factors[warp, lane + 32 * i], f32)
                            acc[2] += uf * kn[candidate, ((lane + 32 * i) // 16) * 20 + lane % 16]
                            acc[3] += uf * qn[candidate, ((lane + 32 * i) // 16) * 20 + lane % 16]
                        acc[2] = T.warp_reduce_sum(acc[2])
                        acc[3] = T.warp_reduce_sum(acc[3])
                        if lane == 0:
                            dk[L + warp] = acc[2]
                            dq[L + warp] = acc[3]
                        T.sync_threads()
                        col0 = 4 * (candidate % 2)
                        pair0 = candidate // 2
                        mx_c = scalars[candidate, 0]
                        sv = scales[K + t]
                        # Preserve the separate scale multiply before adding the
                        # rank-4 term, as in the deployed author's CUDA kernel.
                        mq = T.call_extern(f32, "__fmul_rn",
                                           (projections[pair0, t, col0] + projections[pair0, t, col0 + 2]) * mx_c, sv)
                        yq = T.call_extern(f32, "__fmul_rn",
                                           (projections[pair0, t, col0 + 1] + projections[pair0, t, col0 + 3]) * mx_c, sv)
                        acc[4] = 0.0
                        acc[5] = 0.0
                        for j in T.unroll(L):
                            ub = T.cast(updates[j, t], f32)
                            acc[4] += ub * (weights[j] * dk[j])
                            acc[5] += ub * (weights[j] * dq[j])
                        acc[6] = 0.0
                        acc[7] = 0.0
                        for j in T.unroll(R):
                            qfactor = T.cast(factors[j, K + t], f32)
                            acc[6] += qfactor * dk[L + j]
                            acc[7] += qfactor * dq[L + j]
                        value = T.cast(Mixed[pos_c, 2 * H * K + head * V + t], f32)
                        mk = T.call_extern(f32, "__fmaf_rn", pn_reg[0], mq + acc[6], acc[4])
                        u = scalars[candidate, 3] * (value - mk)
                        mquery = T.call_extern(f32, "__fmaf_rn", pn_reg[0], yq + acc[7], acc[5])
                        y = T.call_extern(f32, "__fmaf_rn", scalars[candidate, 1], u, mquery)
                        Out[pos_c, head, t] = T.cast(y, bf16)
                        k_record = T.cast(kn[candidate, (t // 16) * 20 + t % 16], bf16)
                        u_record = T.cast(u, bf16)
                        # No warp may publish an update while another warp still reads this old window.
                        T.sync_threads()
                        keys[h, t] = k_record
                        updates[h, t] = u_record
                        Kbuf[slot, head, h, t] = k_record
                        Ubuf[slot, head, h, t] = u_record
                        if t < L:
                            w = T.if_then_else(t == h, 1.0, weights[t])
                            weights[t] = w
                            Wbuf[slot, head, t] = w
                            Snap[snapshot, head, t] = w
                        if t == 0:
                            carry[0] = pn_reg[0]
                            Pbuf[slot, head, 0] = pn_reg[0]
                            Hcnt[slot, head] = h + 1
                            Snap[snapshot, head, L] = pn_reg[0]
                            Snap[snapshot, head, L + 1] = T.reinterpret(f32, h + 1)
                        T.sync_threads()

    return fused


def run_fused(state, ssm, mixed, a, b, a_log, dt_bias, route, out):
    assert route.shape[0] == 24 and state.K == state.V == 128
    views = state.views(ssm)
    kernel = make_fused(state.NS, state.HV, state.H, ssm.stride(0))
    snap = ssm.flatten(2)[..., -(state.L + 2):]
    kernel(views["q32"], views["skv"], views["uq"],
           state.Kbuf, state.Ubuf, state.Wbuf, state.Pbuf, state.hcnt, snap,
           mixed.contiguous(), a.reshape(-1, state.HV).contiguous(), b.contiguous(),
           state._p32(a_log) if a_log.dtype != ssm.dtype else a_log,
           (state._p32(dt_bias) if dt_bias.dtype != ssm.dtype else dt_bias).reshape(-1).contiguous(),
           route, out)
