"""Batch-one state bank. Static masks belong to the model, packed tensors to the request."""
from dataclasses import dataclass
import math
import torch


def sylvester(size, device):
    h = torch.ones((1, 1), dtype=torch.float32, device=device)
    while len(h) < size:
        h = torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)), 0)
    if len(h) != size:
        raise ValueError("Hadamard requires a power of two")
    return h / math.sqrt(size)


@dataclass
class Partitions:
    layout: str
    high: torch.Tensor
    low: torch.Tensor
    group: int
    scale_dtype: torch.dtype

    @classmethod
    def make(cls, shape, layout, indices, group=128, scale_dtype=torch.float32):
        heads, key, value = shape
        if layout not in ("col", "row_c", "row_r", "row_g"):
            raise ValueError(layout)
        width = value if layout == "col" else key
        if indices.ndim != 2 or indices.shape[0] != heads or indices.dtype != torch.long:
            raise ValueError("expected per-head long indices")
        high = indices.sort(1).values.contiguous()
        if high.numel() and (int(high.min()) < 0 or int(high.max()) >= width or
                             torch.any(high[:, 1:] == high[:, :-1])):
            raise ValueError("invalid protected indices")
        if layout == "row_g" and value % group:
            raise ValueError("incomplete value group")
        mask = torch.ones((heads, width), dtype=torch.bool, device=indices.device)
        mask.scatter_(1, high, False)
        low = mask.nonzero()[:, 1].reshape(heads, width - high.size(1)).contiguous()
        return cls(layout, high, low, group, scale_dtype)


def gather_rows(x, index):
    return x.gather(1, index[:, :, None].expand(-1, -1, x.shape[2]))


def quantize(x, dim, dtype=torch.float32):
    scale = x.abs().amax(dim=dim, keepdim=True).clamp_min(1e-12) / 127
    if dtype == torch.float16:
        scale = scale.clamp(2.0**-24, 65504.0)
    scale = scale.to(dtype)
    code = (x / scale.float()).round().clamp(-127, 127).to(torch.int8)
    return code.contiguous(), scale.contiguous()


@dataclass
class Packed:
    high: torch.Tensor
    codes: torch.Tensor
    scale: torch.Tensor

    def memory(self):
        return {k: {"shape": list(t.shape), "dtype": str(t.dtype),
                    "bytes": t.untyped_storage().nbytes()}
                for k, t in vars(self).items()}


def pack(x, part):
    if x.ndim != 3 or x.dtype != torch.float32:
        raise ValueError("one logical FP32 state [head,K,V] required")
    y = x.transpose(1, 2) if part.layout == "col" else x
    # gather materializes each surviving compact region, including non-contiguous input.
    high = gather_rows(y, part.high).to(torch.float16).contiguous()
    low = gather_rows(y, part.low)
    if low.shape[1] == 0:
        return Packed(high, low.to(torch.int8), low.new_empty(0, dtype=part.scale_dtype))
    if part.layout == "row_g":
        low = low.reshape(low.shape[0], low.shape[1], -1, part.group)
    dim = 1 if part.layout == "row_c" else -1
    codes, scale = quantize(low, dim, part.scale_dtype)
    return Packed(high, codes, scale)


def unpack(value, part, shape):
    heads, key, vdim = shape
    shape_out = (heads, vdim, key) if part.layout == "col" else shape
    out = torch.empty(shape_out, dtype=torch.float32, device=value.high.device)
    if part.high.size(1):
        out.scatter_(1, part.high[:, :, None].expand_as(value.high), value.high.float())
    if part.low.size(1):
        low = (value.codes.float() * value.scale.float()).reshape(heads, part.low.size(1), shape_out[2])
        out.scatter_(1, part.low[:, :, None].expand_as(low), low)
    return out.transpose(1, 2).contiguous() if part.layout == "col" else out


class ValueBasis:
    """T = S times V transform. Native V readout is restored before norm and gating."""

    def __init__(self, name, h=None, scale=None, order=None):
        self.name, self.h, self.scale, self.order = name, h, scale, order
        self.undo = order.argsort(-1) if order is not None else None

    def _align(self, t, x):
        return t.reshape((1,) * (x.ndim - 2) + t.shape).expand_as(x)

    def encode_vector(self, x):
        if self.name == "H":
            return x.float() @ self.h
        if self.name == "SR":
            return (x.float() / self.scale).gather(-1, self._align(self.order, x))
        return x

    def decode_vector(self, x):
        if self.name == "H":
            return x.float() @ self.h.T
        if self.name == "SR":
            return x.float().gather(-1, self._align(self.undo, x)) * self.scale
        return x

    def state(self, x, inverse=False):
        return (self.decode_vector if inverse else self.encode_vector)(x.transpose(-3, -2)).transpose(-3, -2).contiguous()
