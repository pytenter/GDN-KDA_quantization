"""Batch-one SGLang bench sampler with a compact recurrent bank around its native KDA dispatch."""
from array import array
from collections import Counter
from contextlib import ExitStack
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch
import argparse
import gc
import os
import random
import time
import numpy as np
import torch

from endpoint_protocol import LING_RUN,LING_HISTORY,ints_sha
from generate import generate_verified
from mixed import Packed,ValueBasis,pack,unpack,sylvester
from plans import assets,build,methods
from study import KMODEL,ROOT,digest,read,save_json


def detach_temporal(pool,heads=16):
    # The old pool is used only by SGLang startup, before the first study request.
    # Native conv and ordinary KV state remain under upstream ownership.
    old=pool.mamba_cache
    assert type(old).__name__=="State"
    assert all(v is None for k,v in vars(old).items() if k not in ("conv","temporal"))
    tensor=old.temporal
    assert tensor.dtype==torch.float32 and tuple(tensor.shape[-3:])==(heads,128,128)
    old_shape=list(tensor.shape)
    marker=tensor.new_empty((*tensor.shape[:2],0,0,0))
    storage=tensor.untyped_storage()
    token=storage._weak_ref()
    pool.mamba_cache=replace(old,temporal=marker)
    del storage,tensor,old
    gc.collect()
    try:
        assert torch.UntypedStorage._expired(token),"native FP32 state still referenced"
    finally:torch.UntypedStorage._free_weak_ref(token)
    torch.cuda.empty_cache()
    return dict(startup_temporal_shape=old_shape,old_storage_released=True,permanent_marker_shape=list(marker.shape),
        permanent_marker_bytes=marker.untyped_storage().nbytes())


class RequestBank:
    def __init__(self,model,m,fit,*,prepared=None):
        self.full=m.storage=="fp32";self.shape=model.shape
        if prepared is None:
            self.parts,sr=build(model,m,fit)
            self.basis={i:(ValueBasis("SR",scale=sr[i][0].cuda(),order=sr[i][1].cuda()) if m.basis=="SR"
                            else ValueBasis(m.basis,model.H)) for i in model.layers}
        else:
            self.parts,self.basis=prepared
        self.values={}; self.reads=Counter();self.writes=Counter();self.calls=Counter()
        self.stack=ExitStack(); self.layer=None;self.first={}

    def hook(self,name,fn,dispatcher,kw):
        assert not kw["ssm_states"].numel() and kw["cache_indices"].numel()==1
        assert not kw.get("return_intermediate_states",False)
        i=self.layer;b=self.basis[i];stage="prefill" if name=="extend" else "decode"
        if i in self.values:
            live=self.values[i]
            logical=live if self.full else unpack(live,self.parts[i],self.shape)
            physical=logical.transpose(-1,-2).contiguous().unsqueeze(0)
            self.reads[i]+=1
            if (i,"first_read") not in self.first:self.first[i,"first_read"]=dict(shape=list(physical.shape),dtype=str(physical.dtype))
        else:
            assert stage=="prefill"
            physical=torch.zeros((1,16,128,128),dtype=torch.float32,device="cuda")
        kw["ssm_states"]=physical
        kw["cache_indices"]=torch.zeros_like(kw["cache_indices"])
        if name=="packed_decode":
            qkv=kw["mixed_qkv"];v_dim=kw["num_v_heads"]*kw["head_v_dim"]
            v=qkv[..., -v_dim:].unflatten(-1,(kw["num_v_heads"],kw["head_v_dim"]))
            kw["mixed_qkv"]=torch.cat((qkv[...,:-v_dim],b.encode_vector(v).to(v.dtype).flatten(-2)),dim=-1)
        else:
            v=kw["v"]
            kw["v"]=b.encode_vector(v).to(v.dtype).contiguous()
        result=fn(dispatcher,**kw)
        # The native output already holds S @ H (or SR). Only the exposed core
        # needs the inverse; no extra transform may be applied to kernel state.
        logical=physical[0].transpose(-1,-2).contiguous()
        self.values[i]=logical if self.full else pack(logical,self.parts[i])
        self.writes[i]+=1;self.calls[(name,i)]+=1
        if (i,stage) not in self.first:
            kept=self.values[i]
            self.first[i,stage]=dict(kernel_state_shape=list(physical.shape),
                saved=kept.memory() if isinstance(kept,Packed) else {"dense_bytes":kept.untyped_storage().nbytes()})
        if isinstance(result,tuple):
            assert all(x is None for x in result[1:])
            return (b.decode_vector(result[0]).to(result[0].dtype),)+result[1:]
        return b.decode_vector(result).to(result.dtype)

    def __enter__(self):
        from sglang.srt.layers.attention.linear.kda_backend import KDAAttnBackend,KDAKernelDispatcher
        for name in ("forward_extend","forward_decode"):
            original=getattr(KDAAttnBackend,name)
            def outer(backend,layer,*args,_fn=original,**kw):
                self.layer=int(layer.layer_id)
                return _fn(backend,layer,*args,**kw)
            self.stack.enter_context(patch.object(KDAAttnBackend,name,outer))
        for name in ("extend","decode","packed_decode"):
            original=getattr(KDAKernelDispatcher,name)
            def inner(dispatcher,*args,_fn=original,_name=name,**kw):
                assert not args
                return self.hook(_name,_fn,dispatcher,kw)
            self.stack.enter_context(patch.object(KDAKernelDispatcher,name,inner))
        return self
    def __exit__(self,*args):self.stack.close()


def ling(mode,tasks,*,bank_type=RequestBank,prepare=None,metadata=None,output_base=None):
    assert torch.cuda.device_count()==1
    uuid=str(torch.cuda.get_device_properties(0).uuid).removeprefix("GPU-")
    assert uuid=="ea000002-0000-4000-8000-000000000002",(uuid,os.environ.get("CUDA_VISIBLE_DEVICES"))
    print("Bound Ling physical GPU",uuid,flush=True)
    import sglang.benchmark.one_batch as bench
    from sglang.srt.server_args import ServerArgs
    from sglang.srt.runtime_context import publish
    from sglang.srt.sampling.sampling_params import SamplingParams
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.arg_groups.overrides import resolving_view
    config=read(LING_RUN/"control/REAL_MODEL_EXECUTION_CONTRACT.json")
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    if not tasks and prepare is None:return
    def run(args,ports,bench_args,gpu_id,tp_rank):
        assert gpu_id==tp_rank==0
        publish(args,role="scheduler")
        bench.initialize_moe_config();bench.initialize_fp8_gemm_config();bench.initialize_fp4_gemm_config()
        cfg=resolving_view(args)
        assert cfg.context_length==262144 and cfg.max_running_requests==1 and cfg.sampling_backend=="pytorch"
        wrapper,tok=bench.load_model(args,ports,gpu_id,tp_rank)
        runner=wrapper.torch_runner
        assert runner.model_config.context_len==262144 and runner.max_total_num_tokens>=262144
        pool=runner.req_to_token_pool.mamba_pool
        audit=detach_temporal(pool)
        fit=assets("kda");model=SimpleNamespace(layers=sorted(fit),heads=16,shape=(16,128,128),H=sylvester(128,"cuda"))
        import sglang
        runtime=dict(checkpoint=str(KMODEL),model_config_sha256=digest(KMODEL/"config.json"),
            git_config=digest(LING_HISTORY/"configs/frozen_eval_config.json"),model_index_sha256=digest(KMODEL/"model.safetensors.index.json"),
            sglang=sglang.__version__,torch=torch.__version__,gpu=os.environ["CUDA_VISIBLE_DEVICES"],pool=audit,
            common_server_args=config["common_server_args"],actual_max_tokens=runner.max_total_num_tokens)
        if metadata is None:
            save_json(ROOT/"run/kda/qualification/sglang_pool.json",runtime)
        else:
            runtime.update(metadata)
        def produce(row,label,seed,cap,unit):
            wrapper.clear()
            for x in pool.mamba_cache.conv:x.zero_()
            random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
            sampling=SamplingParams(temperature=1.,top_p=.95,top_k=20,repetition_penalty=1.,sampling_seed=seed,max_new_tokens=cap)
            sampling.normalize(tok)
            req=Req(rid=f"{mode}-{row['id']}-{seed}-{label}",origin_input_text=row["prompt"],origin_input_ids=array("q",row["ids"]),
                    sampling_params=sampling,return_logprob=True,eos_token_ids={156895},vocab_size=157184)
            req.tokenizer=tok;req.full_untruncated_fill_ids=req.origin_input_ids;req.logprob_start_len=-1
            req.set_extend_range(0,len(row["ids"]))
            started=time.monotonic()
            with torch.inference_mode(),bank_type(model,methods("kda")[label],fit) as bank:
                nxt,logits,batch=wrapper.extend([req])
                si=batch.sampling_info
                assert int(si.sampling_seed.item())==seed and si.top_ks.item()==20
                assert abs(si.top_ps.item()-.95)<1e-6
                while True:
                    if not torch.isfinite(logits).all():raise FloatingPointError((label,row["id"],len(req.output_ids)))
                    req.output_ids.append(int(nxt.item()));req.update_finish_state()
                    n=len(req.output_ids)
                    if n%256==0:save_json(unit/"progress.json",dict(tokens=n,elapsed=time.monotonic()-started))
                    if req.finished():break
                    assert n<cap
                    feed=torch.tensor(req.output_ids[-1:],dtype=torch.int64,device="cuda")
                    nxt,logits=wrapper.decode(feed,batch)
                tokens=list(req.output_ids)
                assert int(batch.seq_lens_cpu[0])==len(row["ids"])+len(tokens)-1
                assert {bank.writes[i] for i in model.layers}=={len(tokens)}
                assert {bank.reads[i] for i in model.layers}=={len(tokens)-1}
                assert len(bank.values)==18
                evidence={f"{i}_{phase}":v for (i,phase),v in bank.first.items()}
                finish_name=type(req.finished_reason).__name__
                assert (finish_name=="FINISH_MATCHED_TOKEN" and tokens[-1]==156895 or
                        finish_name=="FINISH_LENGTH" and len(tokens)==cap and 156895 not in tokens)
                return dict(output_ids=tokens,token_sha256_int64le=ints_sha(tokens),stop_ids=[156895],
                    end="eos" if tokens[-1]==156895 else "length",writes_per_layer=len(tokens),next_reads_per_layer=len(tokens)-1,
                    raw_text=tok.decode(tokens,skip_special_tokens=True),raw_text_with_special=tok.decode(tokens,skip_special_tokens=False),
                    native_finish=finish_name,read_write_evidence=evidence,elapsed_seconds=time.monotonic()-started,
                    prefill_write_policy="post-convolution V transformed once, one chunk-end commit, one per decode")
        try:
            if prepare is not None:
                prepare(wrapper,tok,model,fit,runtime)
            if tasks:
                generate_verified("kda",mode,tasks,runtime,produce,output_base=output_base)
        finally:
            if torch.distributed.is_initialized():torch.distributed.destroy_process_group()
    cli=argparse.ArgumentParser();ServerArgs.add_cli_args(cli)
    argv=config["common_server_args"]+["--model-path",str(KMODEL),"--host","127.0.0.1","--port","32478"]
    args=ServerArgs.from_cli_args(cli.parse_args(argv))
    bench.correctness_test=run
    bench.main(args,bench.BenchArgs(correctness_test=True,batch_size=(1,),input_len=(32,),output_len=(12,),cut_len=32))
