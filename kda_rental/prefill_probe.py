"""Trace the first held-out FP prefill on each GPU and bind its logits to its production replay."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0,str(Path.cwd()))
from endpoint_protocol import LING_RUN
from kda_fused_audit import FixedBatch, tensor_sha
from ling_bench import RequestBank, detach_temporal, ling
from mixed import sylvester
from plans import assets, methods
from study import KMODEL, ROOT, panel, read
from deployment import ORIGINAL_UUID, UUIDS, sha, write


def collect(wrapper,tok,model,fit,runtime):
    records, samples, hooks = {}, {}, []
    doc = next(d for d in panel() if d["role"]=="holdout")
    ids = tok(doc["text"],add_special_tokens=False).input_ids[:96]
    reference = read(ROOT/"run/kda_fused/qualification/token_replay.json")["rows"][doc["id"]+"/FP"]["native"][0]
    def remember(name,value):
        if isinstance(value,tuple):
            value = value[0]
        if not isinstance(value,torch.Tensor) or not value.numel() or name in records:
            return
        x = value.detach().contiguous()
        records[name] = dict(full_sha256=tensor_sha(x),dtype=str(x.dtype),shape=list(x.shape))
        flat=x.reshape(-1)
        if name=="last_logits":
            chosen=flat
        else:
            idx=torch.linspace(0,flat.numel()-1, min(flat.numel(),4096),device="cuda",dtype=torch.float64).round().long()
            chosen=flat[idx]
        samples[name]=chosen.float().cpu().numpy()
    for name,module in wrapper.torch_runner.model.named_modules():
        if (".layers.0." in name or name.startswith("layers.0.")) and len(name.split("."))<=7:
            def after(mod,args,output,n=name):
                remember("module."+n,output)
            hooks.append(module.register_forward_hook(after))
    orig=RequestBank.hook
    def trace(self,name,fn,dispatcher,kw):
        if self.layer==0 and name=="extend":
            for key,value in kw.items():
                if key!="ssm_states":
                    remember("layer0.pre_recurrence."+key,value)
            out=orig(self,name,fn,dispatcher,kw)
            remember("layer0.saved",self.values[0])
            remember("layer0.output",out)
            return out
        return orig(self,name,fn,dispatcher,kw)
    with torch.inference_mode(),patch.object(RequestBank,"hook",trace),RequestBank(model,methods("kda")["FP"],fit):
        batch=FixedBatch(wrapper,tok,ids)
        _,logits,_=batch.wrapper.extend([batch.req])
        remember("last_logits",logits)
    for handle in hooks:
        handle.remove()
    assert records["last_logits"]["full_sha256"]==reference["logits"]
    assert records["layer0.saved"]["full_sha256"]==reference["saved_by_layer"]["0"]["fp32"]
    assert np.isfinite(samples["last_logits"]).all()
    opt.out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(opt.out/"prefill_samples.npz",**samples)
    write(opt.out/"prefill_trace.json",dict(gpu=str(torch.cuda.get_device_properties(0).uuid),
          sample=doc["id"],tokens=len(ids),production_hash_verified=True,records=records,
          capture_order=list(records),samples_sha256=sha(opt.out/"prefill_samples.npz")))


def original_reference():
    # This is the original 4090 offload placement, previously verified against the full GPU replay.
    import sglang.benchmark.one_batch as bench
    import sglang.srt.utils.offloader as offloader
    from sglang.srt.server_args import ServerArgs
    from sglang.srt.runtime_context import publish
    available,_=torch.cuda.mem_get_info()
    assert available >= 4500*(1<<20),available
    torch.cuda.set_per_process_memory_fraction(.16)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    flags=list(read(LING_RUN/"control/REAL_MODEL_EXECUTION_CONTRACT.json")["common_server_args"])
    for flag,val in (("--context-length","1024"),("--max-total-tokens","1024"),("--mem-fraction-static",".97")):
        flags[flags.index(flag)+1]=val
    flags+=["--model-path",str(KMODEL),"--cpu-offload-gb","18","--host","127.0.0.1","--port","32816"]
    parser=argparse.ArgumentParser()
    ServerArgs.add_cli_args(parser)
    args=ServerArgs.from_cli_args(parser.parse_args(flags))
    offload=offloader.OffloaderV1.maybe_offload_to_cpu
    def experts_only(self,layer):
        for sub in list(layer.modules()):
            if sub.__class__.__name__=="BailingMoE":
                offload(self,sub.experts)
        return layer
    old=offloader.functional_call
    def functional(module,parameters,args,kwargs):
        return old(module,parameters,args,kwargs,tie_weights=False)
    def run(args,ports,bench_args,gpu_id,tp_rank):
        publish(args,role="scheduler")
        bench.initialize_moe_config();bench.initialize_fp8_gemm_config();bench.initialize_fp4_gemm_config()
        wrapper,tok=bench.load_model(args,ports,gpu_id,tp_rank)
        for module in wrapper.torch_runner.model.modules():
            for attr in ("w_kc","w_vc"):
                value=getattr(module,attr,None)
                if isinstance(value,torch.Tensor) and value.device.type=="cpu":
                    setattr(module,attr,value.cuda())
        detach_temporal(wrapper.torch_runner.req_to_token_pool.mamba_pool)
        fit=assets("kda")
        model=SimpleNamespace(layers=sorted(fit),heads=16,shape=(16,128,128),H=sylvester(128,"cuda"))
        collect(wrapper,tok,model,fit,{})
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
    with patch.object(offloader.OffloaderV1,"maybe_offload_to_cpu",experts_only),patch.object(offloader,"functional_call",functional):
        bench.correctness_test=run
        bench.main(args,bench.BenchArgs(correctness_test=True,batch_size=(1,),input_len=(32,),output_len=(12,),cut_len=32))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("machine", choices=("original","rental"))
    parser.add_argument("out",type=Path)
    opt=parser.parse_args()
    expected=ORIGINAL_UUID if opt.machine=="original" else UUIDS[0].removeprefix("GPU-")
    assert str(torch.cuda.get_device_properties(0).uuid).removeprefix("GPU-")==expected
    if opt.machine=="original":
        original_reference()
    else:
        ling("probe",[],prepare=collect)
