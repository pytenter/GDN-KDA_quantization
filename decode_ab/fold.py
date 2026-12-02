"""Apply per-head value permutations to an isolated TP1 model, then undo them."""
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import torch
import triton
import triton.language as tl


@triton.jit
def _head_norm(X, Z, W, Y, H: tl.constexpr, EPS: tl.constexpr, KIND: tl.constexpr,
               Z_HEAD: tl.constexpr, Z_TOKEN: tl.constexpr):
    row = tl.program_id(0)
    head = row % H
    c = tl.arange(0, 128)
    x = tl.load(X + row * 128 + c).to(tl.float32)
    z = tl.load(Z + (row // H) * Z_TOKEN + head * Z_HEAD + c).to(tl.float32)
    w = tl.load(W + head * 128 + c).to(tl.float32)
    var = tl.sum(x * x, 0) / 128.
    if KIND == "kda":
        inv = 1. / tl.sqrt(var + EPS)
        y = (x * inv * w) * tl.sigmoid(z)
    else:
        inv = tl.rsqrt(var + EPS)
        y = (x * inv * w) * (z * tl.sigmoid(z))
    tl.store(Y + row * 128 + c, y)


def permuted_norm(norm, order, kind):
    heads, width = order.shape
    assert width == 128 and norm.weight.shape == (128,) and norm.bias is None
    assert norm.activation in (("sigmoid",) if kind == "kda" else ("silu", "swish"))
    weight = norm.weight.expand(heads, -1).gather(1, order).contiguous()
    def forward(x, z):
        assert x.is_contiguous() and x.numel() == z.numel() and z.stride(-1) == 1
        z = z.reshape(-1, heads, width)
        output = torch.empty_like(x)
        _head_norm[(x.numel() // width,)](x, z, weight, output, heads, norm.eps, kind,
                                         z.stride(1), z.stride(0))
        return output
    return forward


def contains_weights(module, kind):
    if kind == "gdn":
        return all(hasattr(module, k) for k in ("in_proj_qkvz", "conv1d", "out_proj", "dt_bias"))
    return all(hasattr(module, k) for k in ("fused_qkvbfg_proj", "qkv_conv1d", "o_norm", "o_proj"))


def change(weight, axis, order):
    weight.copy_(weight.index_select(axis, order))


@contextmanager
def fold_weights(runner, fit, kind, mode):
    """Mode 1 permutes only V input and convolution. Mode 2 also permutes gate, norm and output."""
    if not mode:
        yield
        return
    assert mode in (1, 2)
    modules = {m.attn.layer_id: m for m in runner.model.modules() if contains_weights(m, kind)}
    assert set(modules) == set(fit), (sorted(modules), sorted(fit))
    with torch.no_grad(), ExitStack() as stack:
        for layer, module in sorted(modules.items()):
            order = fit[layer]["SR_row_g"]["perm"].to("cuda", torch.long)
            heads, width = order.shape
            assert width == 128
            assert torch.equal(order.sort(dim=1).values, torch.arange(width, device=order.device).expand_as(order))
            flat = (order + 128 * torch.arange(heads, device=order.device)[:, None]).flatten()
            inv = flat.argsort()
            size = flat.numel()
            if kind == "gdn":
                assert module.attn_tp_size == 1 and module.value_dim == size
                proj, conv, norm, out = module.in_proj_qkvz, module.conv1d, module.norm, module.out_proj
                start = 2 * module.key_dim
                gate = start + size
                assert proj.weight.shape[0] == gate + size and norm.norm_before_gate
            else:
                assert module.shard_tp_size == 1 and module.no_kda_lora
                proj, conv, norm, out = module.fused_qkvbfg_proj, module.qkv_conv1d, module.o_norm, module.o_proj
                start, gate = 2 * size, proj.weight.shape[0] - size
                assert module.qkvbfg_sizes[:3] == [size] * 3 and module.qkvbfg_sizes[-2:] == [size] * 2
            assert proj.bias is None and conv.bias is None and out.bias is None
            assert module.attn.conv_weights.data_ptr() == conv.weight.data_ptr()
            fields = [(proj.weight[start:start+size], 0), (conv.weight[start:start+size], 0)]
            if mode == 2:
                fields += [(proj.weight[gate:gate+size], 0), (out.weight, 1)]
                stack.enter_context(patch.object(norm, "forward", permuted_norm(norm, order, kind)))
            for field, dim in fields:
                assert field.shape[dim] == size
                change(field, dim, flat)
                stack.callback(change, field, dim, inv)
        yield
