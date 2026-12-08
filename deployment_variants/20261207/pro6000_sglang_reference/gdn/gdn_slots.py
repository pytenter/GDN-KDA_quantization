"""Slot-aware GDN W16 stores for a single batched model forward."""
import torch
import triton
import triton.language as tl

from gdn_math import _step_slots, _write, fixed_start


@triton.jit
def _pack(Dense, Slots, Codes, Sk, Sv, U, Q, Start, Clock, H:tl.constexpr, N:tl.constexpr):
    head = tl.program_id(0)
    row = tl.program_id(1)
    slot = tl.load(Slots + row).to(tl.int32)
    if slot >= 0:
        idx = slot * H + head
        v, k = tl.arange(0, 128), tl.arange(0, 128)
        values = tl.load(Dense + ((row * H + head) * 128 + v[:,None]) * 128 + k[None,:])
        _write(values, Codes, Sk, Sv, U, Q, Start, idx, k, v, N)
        if head == 0:
            tl.store(Clock + slot, 0)


@triton.jit
def _increment(Clock, Slots, N:tl.constexpr, B:tl.constexpr):
    row = tl.arange(0,B)
    slot = tl.load(Slots + row, row < N, -1)
    active = (row < N) & (slot >= 0)
    value = tl.load(Clock + slot, active, 0)
    tl.store(Clock + slot,value + 1,active)


@triton.jit
def _copy_slot(Dst, Src, DstSlot, SrcSlot, W:tl.constexpr, B:tl.constexpr):
    row = tl.program_id(0)
    item = tl.program_id(1) * B + tl.arange(0,B)
    d = tl.load(DstSlot+row)
    s = tl.load(SrcSlot+row)
    active = (d >= 0) & (s >= 0) & (item < W)
    v = tl.load(Src+s.to(tl.int64)*W+item,active,0)
    tl.store(Dst+d.to(tl.int64)*W+item,v,active)


class Store:
    field_names = ("codes","sk","sv","u","q","keys","deltas","decays","clock")

    def __init__(self, slots, heads=32, device="cuda"):
        self.heads, self.capacity = heads, slots
        def zeros(shape, dtype):
            return torch.zeros((slots,*shape),device=device,dtype=dtype)
        self.codes = zeros((heads,128,128),torch.int8)
        self.sk = zeros((heads,128),torch.float32)
        self.sv = zeros((heads,128),torch.float32)
        self.u = zeros((heads,4,128),torch.float16)
        self.q = zeros((heads,4,128),torch.float16)
        self.keys = zeros((heads,16,128),torch.float32)
        self.deltas = zeros((heads,16,128),torch.float32)
        self.decays = zeros((heads,16),torch.float32)
        self.clock = zeros((),torch.int32)
        self.start = fixed_start(torch.device(device))

    def packed(self):
        return self.codes,self.sk,self.sv,self.u,self.q

    def pack(self, dense, slots):
        assert dense.shape == (slots.numel(),self.heads,128,128)
        assert dense.is_contiguous() and dense.dtype==torch.float32
        _pack[(self.heads,slots.numel())](dense,slots,*self.packed(),self.start,self.clock,
                                         self.heads,3,num_warps=8)

    def step(self, kw, slots):
        qkv = kw["mixed_qkv"].contiguous()
        a, b = kw["a"].contiguous(), kw["b"].contiguous()
        rows = slots.numel()
        query_heads, rest = divmod(qkv.shape[-1]-self.heads*128,256)
        assert qkv.shape[0]==rows and not rest and query_heads and self.heads%query_heads==0
        out = qkv.new_empty((1,rows,self.heads,128))
        _step_slots[(self.heads,rows)](qkv,a,b,kw["A_log"],kw["dt_bias"],*self.packed(),
                      self.start,self.keys,self.deltas,self.decays,self.clock,slots,out,
                      self.heads,query_heads,num_warps=8)
        _increment[(1,)](self.clock,slots,rows,triton.next_power_of_2(rows))
        return out

    def copy_from(self, other, dest, src):
        assert dest.shape==src.shape and self.heads==other.heads
        for name in self.field_names:
            d,s = getattr(self,name),getattr(other,name)
            width = d[0].numel()
            _copy_slot[(dest.numel(),triton.cdiv(width,1024))](d,s,dest,src,width,1024,num_warps=4)

    def receipt(self):
        return {n:dict(shape=list(getattr(self,n).shape),dtype=str(getattr(self,n).dtype),
                       bytes=getattr(self,n).numel()*getattr(self,n).element_size()) for n in self.field_names}
