"""Check the batch slot port against the frozen single-request KDA math."""
import argparse
from collections import Counter
import json
from pathlib import Path

import torch

from kda_reference_step import _prefill, _step
from kda_slots import KdaStore

parser=argparse.ArgumentParser()
parser.add_argument("out",type=Path)
args=parser.parse_args()
torch.manual_seed(5177)
torch.cuda.manual_seed_all(5177)
assert torch.cuda.get_device_capability() == (12,0)
heads=16
device="cuda"
batched=KdaStore(7,heads)
singles=[KdaStore(1,heads) for _ in range(2)]
slots=torch.tensor([5,2],device=device,dtype=torch.int32)
single_index=torch.zeros(1,device=device,dtype=torch.int32)
dense=torch.randn(2,heads,128,128,device=device)*0.032
batched.pack(dense,slots)
for row, ref in enumerate(singles):
    _prefill[(heads,)](dense[row],*ref.packed(),ref.start,3,num_warps=8)

loga=torch.randn(heads,device=device,dtype=torch.float32)-2.0
bias=torch.randn(heads*128,device=device,dtype=torch.float32)
def sample():
    return dict(mixed_qkv=torch.randn(2,3*heads*128,device=device,dtype=torch.bfloat16),
                a=torch.randn(2,heads*128,device=device,dtype=torch.bfloat16),
                b=torch.randn(2,heads,device=device,dtype=torch.bfloat16),
                A_log=loga, dt_bias=bias, scale=128**-.5, lower_bound=-5.0)

def reference(ref, inputs, row):
    out=inputs["mixed_qkv"].new_empty((1,1,heads,128))
    _step[(heads,)](inputs["mixed_qkv"][row:row+1],inputs["a"][row:row+1],inputs["b"][row:row+1],
                    loga,bias,*ref.packed(),ref.start,ref.keys,ref.deltas,ref.decays,ref.clock,out,out,
                    heads,heads,inputs["lower_bound"],inputs["scale"],False,num_warps=8)
    ref.clock.add_(1)
    return out

def fields(actual, index, reference):
    for name in actual.field_names:
        x,y=getattr(actual,name)[index],getattr(reference,name)[0]
        assert torch.equal(x,y),(name,index,x.dtype,(x.float()-y.float()).abs().max().item())

for row, ref in enumerate(singles):
    fields(batched, int(slots[row]), ref)
pad_slots = torch.tensor([5,-1],device=device,dtype=torch.int32)
for _ in range(9):
    sample_inputs=sample()
    active=batched.step(sample_inputs,pad_slots)
    assert torch.equal(active[:,:1],reference(singles[0],sample_inputs,0))
    assert active[:,1:].count_nonzero().item() == 0
fields(batched,5,singles[0])
fields(batched,2,singles[1])
cgraph=torch.cuda.CUDAGraph()
captured_inputs=sample()
with torch.cuda.graph(cgraph):
    actual=batched.step(captured_inputs,slots)
assert batched.clock[slots].tolist() == [9,0]
boundaries=Counter()
for _ in range(40):
    n=[int(ref.clock.item()) for ref in singles]
    inputs=sample()
    for name in ("mixed_qkv","a","b"):
        captured_inputs[name].copy_(inputs[name])
    cgraph.replay()
    for row,ref in enumerate(singles):
        expected=reference(ref,inputs,row)
        section=actual[:,row:row+1]
        assert torch.isfinite(section).all()
        assert torch.equal(section,expected),(row,n[row],(section.float()-expected.float()).abs().max().item())
        fields(batched,int(slots[row]),ref)
        if n[row]%16 == 15:
            boundaries[row]+=1
assert all(n>=2 for n in boundaries.values())
print("Slot-aware KDA equals both frozen single-request references.",flush=True)
args.out.write_text(json.dumps(dict(requests=2, dtype="BF16 inputs / INT8 checkpoints / FP32 window",
    independent_slots=slots.tolist(), graph_replays=40, boundary_writes=boundaries, equal_outputs=True,
    equal_persistent_fields=True, fixture="synthetic KDA step; full-model qualification is separate",
    gpu=torch.cuda.get_device_name(), cap=torch.cuda.get_device_capability()),indent=2)+"\n")
