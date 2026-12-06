"""TileLang Tensor Core readout for SGLang's existing Ling W16 slot storage."""
import functools

import tilelang
import tilelang.language as T
import torch
import triton
import triton.language as tl

from kda_readout_math import add_compensators, decode_inputs, history_vectors, paired_mma_operands
from kda_reference_math import _native_dot


@triton.jit
def _prepare(QKV, A, B, LOG_A, BIAS, SK, SV, U, Q, KEYS, DELTAS, DECAYS, CLOCK, SLOTS,
             B_OPERAND, AUX, GATE, H: tl.constexpr, HQ: tl.constexpr, LOWER: tl.constexpr, SCALE: tl.constexpr):
    head, row = tl.program_id(0), tl.program_id(1)
    slot = tl.load(SLOTS + row).to(tl.int32)
    position = tl.load(CLOCK + tl.maximum(slot, 0)) % 16
    if slot >= 0 and position != 15:
        h = slot * H + head
        k, v = tl.arange(0, 128), tl.arange(0, 128)
        key, query, val, decay, beta = decode_inputs(QKV, A, B, LOG_A, BIAS, row, head, k, v, H, HQ, LOWER, SCALE)
        m_k, m_q, cumulative = history_vectors(KEYS, DELTAS, DECAYS, h, position, k, v, key, query, decay)
        ck, cq = cumulative * key, cumulative * query
        m_k, m_q = add_compensators(U, Q, h, k, v, ck, cq, m_k, m_q)
        sk = tl.load(SK + h * 128 + k)
        operands, operand_scale = paired_mma_operands(sk * ck, sk * cq)
        sv = tl.load(SV + h * 128 + v) * (operand_scale * (1. / 127.))
        kh_q = tl.sum(_native_dot(key[None, :], query[None, :], 1), axis=0)
        batch_head = row * H + head
        column = tl.arange(0, 16)
        tl.store(B_OPERAND + (batch_head * 128 + k[:, None]) * 16 + column[None, :], operands)
        tl.store(AUX + (batch_head * 4 + 0) * 128 + v, m_k)
        tl.store(AUX + (batch_head * 4 + 1) * 128 + v, m_q)
        tl.store(AUX + (batch_head * 4 + 2) * 128 + v, val)
        tl.store(AUX + (batch_head * 4 + 3) * 128 + v, sv)
        tl.store(GATE + batch_head * 2, beta)
        tl.store(GATE + batch_head * 2 + 1, kh_q)
        record = (h * 16 + position) * 128
        tl.store(KEYS + record + k, key)
        tl.store(DECAYS + record + k, decay)


@tilelang.jit(pass_configs={"tl.disable_wgmma": True})
def _make_projection(capacity, rows, heads, tile_v=64):
    @T.prim_func
    def project(
        codes: T.Tensor((capacity, heads, 128, 128), "int8"),
        operands: T.Tensor((rows, heads, 128, 16), "float16"),
        auxiliary: T.Tensor((rows, heads, 4, 128), "float32"),
        gate: T.Tensor((rows, heads, 2), "float32"),
        slots: T.Tensor((rows,), "int32"),
        clock: T.Tensor((capacity,), "int32"),
        deltas: T.Tensor((capacity, heads, 16, 128), "float32"),
        output: T.Tensor((rows, heads, 128), "bfloat16"),
    ):
        with T.Kernel(128 // tile_v, heads, rows, threads=128) as (block_v, head, row):
            left = T.alloc_shared((tile_v, 128), "float16")
            right = T.alloc_shared((128, 16), "float16")
            acc = T.alloc_fragment((tile_v, 16), "float32")
            projected = T.alloc_shared((tile_v, 16), "float32")
            slot = slots[row]
            pos = clock[T.max(slot, 0)] % 16
            if slot >= 0 and pos != 15:
                for i, k in T.Parallel(tile_v, 128):
                    left[i, k] = T.cast(codes[slot, head, block_v * tile_v + i, k], "float16")
                for k, j in T.Parallel(128, 16):
                    right[k, j] = operands[row, head, k, j]
                T.clear(acc)
                T.gemm(left, right, acc)
                T.copy(acc, projected)
                for i in T.Parallel(tile_v):
                    v = block_v * tile_v + i
                    scale = auxiliary[row, head, 3, v]
                    m_k = (projected[i, 0] + projected[i, 2]) * scale + auxiliary[row, head, 0, v]
                    m_q = (projected[i, 1] + projected[i, 3]) * scale + auxiliary[row, head, 1, v]
                    delta = (auxiliary[row, head, 2, v] - m_k) * gate[row, head, 0]
                    output[row, head, v] = T.cast(m_q + delta * gate[row, head, 1], "bfloat16")
                    deltas[slot, head, pos, v] = delta

    return project


@functools.lru_cache(maxsize=8)
def projection(capacity, rows, heads):
    assert torch.cuda.get_device_capability() == (12, 0)
    return _make_projection(capacity, rows, heads)


def tilelang_readout(store, qkv, a, b, kw, slots, out, query_heads):
    rows, heads = slots.numel(), store.heads
    assert qkv.dtype == torch.bfloat16
    slots = slots.to(dtype=torch.int32).contiguous()
    operation = projection(store.capacity, rows, heads)
    operands = torch.empty((rows, heads, 128, 16), device=qkv.device, dtype=torch.float16)
    aux = torch.empty((rows, heads, 4, 128), device=qkv.device, dtype=torch.float32)
    gate = torch.empty((rows, heads, 2), device=qkv.device, dtype=torch.float32)
    _prepare[(heads, rows)](qkv, a, b, kw["A_log"], kw["dt_bias"], store.sk, store.sv, store.u, store.q,
                            store.keys, store.deltas, store.decays, store.clock, slots, operands, aux, gate,
                            heads, query_heads, kw.get("lower_bound"), kw["scale"], num_warps=8)
    operation(store.codes, operands, aux, gate, slots, store.clock, store.deltas, out.view(rows, heads, 128))
