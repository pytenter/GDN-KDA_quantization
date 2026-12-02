"""Low-memory preflight on real Ling layer-0 token drives while the current formal request finishes."""
import argparse
from importlib import import_module
from statistics import median
from types import SimpleNamespace
from unittest.mock import patch
import time
import torch

from endpoint_protocol import ints_sha
from study import KMODEL,ROOT,digest,panel,read,save_json

DEST=ROOT/"run/kda_fused/qualification"
DRIVES=DEST/"heldout_layer0.pt"


@torch.inference_mode()
def capture():
    from safetensors import safe_open
    from transformers import AutoConfig,AutoTokenizer
    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    from transformers.cache_utils import DynamicCache
    from capture import torch_file
    assert str(torch.cuda.get_device_properties(0).uuid).removeprefix("GPU-")=="ea000002-0000-4000-8000-000000000002"
    cls=get_class_from_dynamic_module("modeling_bailing_moe_v3.BailingMoeV3ForCausalLM",str(KMODEL),local_files_only=True)
    mod=import_module(cls.__module__)
    config=AutoConfig.from_pretrained(str(KMODEL),trust_remote_code=True,local_files_only=True)
    attn=mod.BailingMoeV3KimiDeltaAttention(config,layer_idx=0).eval().bfloat16()
    norm=mod.BailingMoeV3RMSNorm(config.hidden_size,eps=config.rms_norm_eps).bfloat16()
    index=read(KMODEL/"model.safetensors.index.json")["weight_map"]
    stamp=read(ROOT/"run/kda/checkpoint_manifest.json")["checked_files"]
    prefix="model.layers.0.attention."
    shard=index["model.word_embeddings.weight"]
    fields=[prefix+k for k in attn.state_dict()]+["model.layers.0.input_layernorm.weight"]
    assert all(index[k]==shard for k in fields) and digest(KMODEL/shard)==stamp[shard]
    tokenizer=AutoTokenizer.from_pretrained(str(KMODEL),trust_remote_code=True,local_files_only=True)
    d=next(d for d in panel() if d["role"]=="holdout")
    ids=tokenizer(d["text"],add_special_tokens=False).input_ids[:224]
    with safe_open(str(KMODEL/shard),framework="pt",device="cpu") as f:
        attn.load_state_dict({k:f.get_tensor(prefix+k) for k in attn.state_dict()},strict=True)
        norm.load_state_dict({"weight":f.get_tensor("model.layers.0.input_layernorm.weight")},strict=True)
        embedded=f.get_tensor("model.word_embeddings.weight")[torch.tensor(ids)].bfloat16().cuda()
    attn.cuda();norm.cuda()
    raw=[]
    def beta_hook(_,args,value):raw.append(value.detach().reshape(1,16).clone())
    drv=[]
    original=mod.fused_recurrent_kda
    def record(**kw):
        qkv=torch.cat([kw[x].reshape(1,-1) for x in ("q","k","v")],-1)
        drv.append(dict(mixed_qkv=qkv.cpu(),a=kw["g"].reshape(1,-1).cpu(),b=raw.pop().cpu()))
        return original(**kw)
    cache=DynamicCache()
    attn(norm(embedded[None,:96]),past_key_value=cache)
    state=cache.layers[0].keys[0].detach().cpu().clone().float()
    assert state.shape==(16,128,128)
    hook=attn.b_proj.register_forward_hook(beta_hook)
    try:
        with patch.object(mod,"fused_recurrent_kda",record):
            for i in range(96,len(ids)):attn(norm(embedded[None,i:i+1]),past_key_value=cache)
    finally:hook.remove()
    assert len(drv)==128 and not raw
    torch_file(DRIVES,dict(state=state,ids=ids,document=d["id"],document_sha256=d["sha"],drives=drv,
                           A_log=attn.A_log.detach().cpu().float(),dt_bias=attn.dt_bias.detach().cpu().float(),
                           lower_bound=attn.lower_bound,checkpoint_shard_sha256=stamp[shard]))
    save_json(DEST/"layer_drives.json",dict(document=d["id"],ids_sha256=ints_sha(ids),layers=[0],steps=len(drv),
        capture="real Ling first layer, HF post-convolution QKV and pre-sigmoid gates",file_sha256=digest(DRIVES)))


@torch.inference_mode()
def compare(profile_only=False):
    from sglang.srt.batch_invariant_ops.batch_invariant_ops import enable_batch_invariant_mode
    enable_batch_invariant_mode()
    from mixed import sylvester,pack
    from plans import methods,assets
    from ling_bench import RequestBank
    from kda_fast_state import CompactLayer
    from kda_kernel_check import copy_packed,reference
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    uuid=str(torch.cuda.get_device_properties(0).uuid).removeprefix("GPU-")
    assert uuid=="ea000002-0000-4000-8000-000000000002"
    assert digest(DRIVES)==read(DEST/"layer_drives.json")["file_sha256"]
    d=torch.load(DRIVES,map_location="cpu",weights_only=True)
    state=d["state"].cuda()
    fixed=dict(A_log=d["A_log"].cuda().contiguous(),dt_bias=d["dt_bias"].cuda().contiguous(),
               lower_bound=d["lower_bound"],scale=128**-.5,head_v_dim=128,num_v_heads=16)
    inputs=[{**fixed,**{k:v.cuda() for k,v in a.items()}} for a in d["drives"]]
    model=SimpleNamespace(layers=[0],heads=16,H=sylvester(128,"cuda"),shape=(16,128,128))
    fit=assets("kda")
    record={}
    for label in ("H8","H_row_r_16","H_G32_16","DAMP16","I8","SR_G32_8","H_G32_8","H_row_r_random11939"):
        if profile_only and label!="H_row_r_16":continue
        bank=RequestBank(model,methods("kda")[label],fit)
        part,basis=bank.parts[0],bank.basis[0]
        codec=CompactLayer(part,basis)
        # This frozen check rotates the very same floating initial state for both
        # paths; the full-model audit separately verifies the production chunk end.
        p=pack(basis.state(state),part)
        a,b=copy_packed(p),copy_packed(p)
        if profile_only:
            from torch.profiler import profile,ProfilerActivity
            launches={}
            for path in ("original","fused"):
                work=lambda: reference(a,part,basis,inputs[0]) if path=="original" else codec.step(b,inputs[0])
                work()
                torch.cuda.synchronize()
                with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA]) as trace:
                    work();torch.cuda.synchronize()
                names=[e.name for e in trace.events() if e.device_type==torch.autograd.DeviceType.CUDA]
                launches[path]=names
            assert len(launches["fused"])==1 and "_decode" in launches["fused"][0]
            save_json(DEST/"kernel_launches.json",dict(method=label,gpu=uuid,layer=0,kernels=launches,
                      kernel_sha256=digest(ROOT/"kda_fast_state.py")))
            print("CUDA activities per layer",{p:len(k) for p,k in launches.items()},flush=True)
            return
        for i,kw in enumerate(inputs):
            ref,_,a=reference(a,part,basis,kw)
            got=codec.step(b,kw)
            pairs={"out":(got,ref),**{k:(getattr(a,k),getattr(b,k)) for k in vars(a)}}
            for field,(x,y) in pairs.items():
                if not torch.equal(x,y):
                    failure=dict(label=label,step=i,field=field,changed=int((x!=y).sum()),max_abs=float((x.float()-y.float()).abs().max()))
                    save_json(DEST/"token_layer_difference.json",failure)
                    raise ValueError(failure)
        elapsed={"original":[],"fused":[]}
        for name in ("original","fused","fused","original","original","fused"):
            cur=copy_packed(p)
            torch.cuda.synchronize()
            start=time.perf_counter()
            for kw in inputs:
                if name=="original":_,_,cur=reference(cur,part,basis,kw)
                else:codec.step(cur,kw)
            torch.cuda.synchronize()
            elapsed[name].append(1000*(time.perf_counter()-start)/len(inputs))
        med={k:median(v) for k,v in elapsed.items()}
        record[label]=dict(steps=len(inputs),readout_and_all_packed_values_exact=True,ms_per_layer_step=elapsed,
                           median_ms=med,speedup=med["original"]/med["fused"])
        print("layer A/B",label,record[label],flush=True)
        save_json(DEST/"token_layer_comparison.json",dict(gpu=uuid,document=d["document"],ids_sha256=ints_sha(d["ids"]),
            context="frozen drives, one KDA layer; concurrent original endpoint on the same GPU",rows=record,
            kernel_sha256=digest(ROOT/"kda_fast_state.py")))
    assert len(record)==8


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("action",choices=("capture","compare","profile"))
    action=p.parse_args().action
    if action=="capture":capture()
    else:compare(action=="profile")
