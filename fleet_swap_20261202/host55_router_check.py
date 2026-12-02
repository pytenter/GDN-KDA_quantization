"""Validate the real Ling grouped-expert routing shape on one SM86 device."""
import json
import hashlib
import os
from pathlib import Path
import sys

import torch
from host55 import DEVICES, ROOT55


def reference(x, bias, scale):
    # FlashInfer's CUDA implementation computes sigmoid with tanh in float32.
    probability = torch.tanh(x * .5) * .5 + .5
    biased = probability + bias
    grouped = biased.reshape(len(x), 8, 16)
    scores = grouped.sort(dim=-1, descending=True, stable=True).values[:, :, :2].sum(dim=-1)
    keep = torch.zeros_like(scores, dtype=torch.bool)
    keep.scatter_(1,scores.argsort(dim=-1, descending=True, stable=True)[:, :4], True)
    chosen = biased.masked_fill(~keep.repeat_interleave(16, dim=-1), -torch.inf)
    ids = chosen.argsort(dim=-1, descending=True, stable=True)[:, :8]
    weights = probability.gather(1, ids)
    return ids, weights / (weights.sum(dim=-1, keepdim=True)+1e-20) * scale


def check(slot, implementation):
    assert len(torch.cuda.get_device_name()) and torch.cuda.device_count()==1
    assert "GPU-"+str(torch.cuda.get_device_properties(0).uuid).removeprefix("GPU-")==DEVICES[slot]
    assert torch.cuda.get_device_capability()==(8,6)
    rng=torch.Generator().manual_seed(8128)
    x=torch.randn((129,128),generator=rng)
    bias=torch.randn((128,),generator=rng)*.12
    fixtures=[("prefill",x,bias),("decode",x[:1],bias)]
    crafted=torch.full((1,8,16),-4.)
    crafted[:,0,:2]=4.
    crafted[:,1:5,0]=3.
    crafted[:,1:5,1]=2.8
    fixtures.append(("tied_top_two",crafted.reshape(1,128),torch.zeros(128)))
    rows=[]
    if implementation=="sglang_sm86_native":
        from host55_router import install
        install()
    for name, scores, bias in fixtures:
        cold=scores.cuda(); offset=bias.cuda()
        for scale in (1.,2.5):
            expected_id,expected_weight=reference(scores,bias,scale)
            if implementation=="flashinfer_native":
                from flashinfer.fused_moe.fused_routing_dsv3 import get_dsv3_fused_routing_module
                wt=torch.empty((len(scores),8),device="cuda",dtype=torch.float32)
                ids=torch.empty_like(wt,dtype=torch.int32)
                get_dsv3_fused_routing_module().NoAuxTc(cold,offset,8,4,8,scale,wt,ids,False)
            else:
                from sglang.srt.layers.moe.topk import biased_grouped_topk_gpu
                assert (os.environ.get("SGLANG_OPT_USE_JIT_KERNEL_GROUPED_TOPK")=="1") == (implementation=="sglang_triton")
                wt,ids=biased_grouped_topk_gpu(cold,cold,offset,8,True,8,4,0,scale,True)
            torch.cuda.synchronize()
            # Compare by expert identity, allowing either ordering of tied entries.
            idx, order=ids.cpu().sort(dim=-1)
            ref, reforder=expected_id.sort(dim=-1)
            err=(wt.cpu().gather(1,order)-expected_weight.gather(1,reforder)).abs().max().item()
            identical=torch.equal(idx.long(),ref)
            row=dict(case=name,tokens=len(scores),scale=scale,expert_sets_identical=identical,max_abs_weight_error=err)
            if implementation=="sglang_sm86_native":
                row["weights_sha256"]=hashlib.sha256(wt.contiguous().cpu().numpy().tobytes()).hexdigest()
                row["ids_sha256"]=hashlib.sha256(ids.contiguous().cpu().numpy().tobytes()).hexdigest()
            rows.append(row)
    result=dict(uuid=DEVICES[slot],implementation=implementation,rows=rows)
    path=ROOT55/"ops"/(slot+"-"+implementation+"-routing.json")
    if path.exists():assert json.loads(path.read_bytes())==result
    else:path.write_text(json.dumps(result,sort_keys=True)+"\n")
    print(json.dumps(result),flush=True)
    assert all(r["expert_sets_identical"] and r["max_abs_weight_error"]<2e-6 for r in rows)


if __name__=="__main__":
    check(sys.argv[1],sys.argv[2])
