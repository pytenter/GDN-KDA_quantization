"""Run native FP32, R128, frozen DAMP16, or archived dense LeapQuant W16."""

from argparse import ArgumentParser
from array import array
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import importlib
import os
import random
import sys
import time

import numpy as np
import torch

from archive import BASE, FP, FP_RELEASE, LQ, LQ_RELEASE, digest, load
from records import ROOT, save, utc
from run_common import ATTEMPT, MODE, ROUND, SLOT, common_args, manifest, run_jobs, setup


def install_rows():
    import spec_adapter as adapter
    from kda_fast_state import CompactLayer
    from mixed import ValueBasis, pack, sylvester
    from plans import assets, build, methods

    fit = assets("kda")
    config=load(ROOT/"campaign.json")
    fit_root=BASE/"source/gpu2/run/kda/fit"
    assert digest(fit_root/"masks_frozen.json")==config["fit_sha256"]
    assert {name:digest(fit_root/name) for name in config["fit_layers"]}==config["fit_layers"]
    method = methods("kda")["I8" if MODE=="r128" else "DAMP16"]
    assert (method.basis,method.layout,method.n)==(("I","row_r",0) if MODE=="r128" else ("SR","row_g",16))
    model=SimpleNamespace(layers=list(fit),heads=16,shape=(16,128,128))
    choices=[]

    class RowLayer:
        def __init__(self, heads, H):
            assert heads==16
            if not choices:
                parts,sr=build(model,method,fit)
                choices.extend((i,parts[i],ValueBasis("SR",scale=sr[i][0].cuda(),order=sr[i][1].cuda())
                    if method.basis=="SR" else ValueBasis("I",H)) for i in model.layers)
            self.ordinal,self.part,self.basis=choices.pop(0)
            self.codec=CompactLayer(self.part,self.basis)
            self.packed=pack(torch.zeros((16,128,128),device="cuda",dtype=torch.float32),self.part)
            self.writes=torch.zeros(1,device="cuda",dtype=torch.int64)

        def prefill(self,fn,dispatcher,kw):
            state=torch.zeros((1,16,128,128),device="cuda",dtype=torch.float32)
            assert kw["cache_indices"].numel()==1 and not kw.get("return_intermediate_states",False)
            encoded=self.basis.encode_vector(kw["v"]).to(kw["v"].dtype).contiguous()
            result=fn(dispatcher,**dict(kw,v=encoded,ssm_states=state,cache_indices=torch.zeros_like(kw["cache_indices"])))
            actual=pack(state[0].transpose(-1,-2).contiguous(),self.part)
            for name in ("codes","scale","high"):
                getattr(self.packed,name).copy_(getattr(actual,name))
            self.writes.zero_()
            def decode(value):
                return self.basis.decode_vector(value).to(value.dtype)
            return (decode(result[0]),)+result[1:] if isinstance(result,tuple) else decode(result)

        def step(self,codec,kw):
            output=codec.step(self.packed,kw)
            self.writes.add_(1)
            return output

        def verify(self,kw):
            raise RuntimeError("Ordinary row-wise decoding must not enter NEXTN verification")

    adapter.Layer=RowLayer
    adapter.install()
    return adapter,method


def row_sample(wrapper,tok,graph,case,seed,dest,settings):
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.sampling.sampling_params import SamplingParams
    wrapper.clear()
    for c in wrapper.torch_runner.req_to_token_pool.mamba_pool.mamba_cache.conv:
        c.zero_()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    ids=case["ids"]
    eos=settings["EOS"]
    params=SamplingParams(temperature=settings["temperature"],top_k=settings["top_k"],top_p=settings["top_p"],
        repetition_penalty=settings["repetition_penalty"],sampling_seed=seed,max_new_tokens=case["cap"])
    params.normalize(tok)
    req=Req(rid=f"{MODE}-{case['id']}-{seed}",origin_input_text=case["prompt"],origin_input_ids=array("q",ids),
        sampling_params=params,return_logprob=True,eos_token_ids={eos},vocab_size=157184)
    req.tokenizer=tok
    req.full_untruncated_fill_ids=req.origin_input_ids
    req.logprob_start_len=-1
    req.set_extend_range(0,len(ids))
    replays=0
    original=graph.execute
    def replay(*args,**kwargs):
        nonlocal replays
        replays+=1
        return original(*args,**kwargs)
    started=time.monotonic()
    with patch.object(graph,"execute",replay):
        nxt,logits,batch=wrapper.extend([req])
        info=batch.sampling_info
        assert info.sampling_seed.item()==seed and info.top_ks.item()==settings["top_k"]
        assert abs(info.top_ps.item()-settings["top_p"])<1.e-6
        while True:
            assert torch.isfinite(logits).all().item()
            req.output_ids.append(int(nxt.item()))
            req.update_finish_state()
            count=len(req.output_ids)
            if count==1 or count%512==0:
                save(dest/"progress.json",dict(tokens=count,elapsed_seconds=time.monotonic()-started,updated=utc()))
            if req.finished():
                break
            assert count<case["cap"]
            nxt,logits=wrapper.decode(torch.tensor(req.output_ids[-1:],device="cuda",dtype=torch.int64),batch)
    tokens=list(req.output_ids)
    assert len(tokens)==1+replays and eos not in tokens[:-1]
    assert int(batch.seq_lens_cpu[0])==len(ids)+replays
    assert tokens[-1]==eos or len(tokens)==case["cap"]
    return dict(output_ids=tokens,raw_text=tok.decode(tokens,skip_special_tokens=True),
        graph_replays=replays,end="eos" if tokens[-1]==eos else "length",
        requested_seed=seed,elapsed_seconds=time.monotonic()-started)


@torch.inference_mode()
def main():
    import sglang.benchmark.one_batch as bench
    from sglang.srt.runtime_context import publish
    from sglang.srt.server_args import ServerArgs
    from host55_router import install

    protocol,ready,source,source_sha=setup()
    argv,reference=common_args()
    assert argv[argv.index("--model-path")+1]==ready["target"]
    is_row=MODE in ("r128","damp16")
    os.environ["LEAP_RUN"]=str(LQ)
    os.environ["LEAP_SLOT"]=SLOT
    install()
    legacy,adapter,method=None,None,None
    if is_row:
        adapter,method=install_rows()
    else:
        legacy=importlib.import_module("formal")
        release=(FP/"releases"/FP_RELEASE) if MODE=="fp" else (LQ/"releases"/LQ_RELEASE)
        assert Path(legacy.__file__).parent==release
        if MODE=="leap":
            import spec_adapter as adapter
            from leap_layer import install as install_leap
            install_leap()
    parser=ArgumentParser()
    ServerArgs.add_cli_args(parser)
    settings=ServerArgs.from_cli_args(parser.parse_args(argv))
    assert settings.tp_size==1 and settings.speculative_algorithm is None
    manifest(protocol,argv,reference,source,source_sha,upstream_release=(
        FP_RELEASE if MODE=="fp" else LQ_RELEASE if MODE=="leap" else None),
        method=vars(method) if method else MODE)

    def execute(args,ports,bench_args,gpu_id,tp_rank):
        assert gpu_id==tp_rank==0
        publish(args,role="scheduler")
        bench.initialize_moe_config()
        bench.initialize_fp8_gemm_config()
        bench.initialize_fp4_gemm_config()
        wrapper,tok=bench.load_model(args,ports,gpu_id,tp_rank)
        runner=wrapper.torch_runner
        try:
            graph=runner.decode_cuda_graph_runner
            assert graph is not None and graph.capture_bs==[1]
            assert runner.model_config.context_len==262144 and runner.max_total_num_tokens>=262144
            if MODE=="fp":
                receipt=legacy.qualify(wrapper,tok,graph,ATTEMPT)
                def produce(case,seed,dest):
                    r=legacy.produce(wrapper,tok,graph,case,seed,protocol["sampler"],dest,ATTEMPT)
                    return dict(r,requested_seed=seed,upstream_protocol_sha256=r["protocol_sha256"])
            elif MODE=="leap":
                layers=adapter.MANAGER.layers
                assert len(layers)==18 and load(ATTEMPT/"bound.json")["native_dense_bytes"]==0
                receipt=legacy.qualify(wrapper,tok,layers,graph)
                def produce(case,seed,dest):
                    r=legacy.produce(wrapper,tok,layers,graph,case,seed,dest,protocol["sampler"])
                    return dict(r,requested_seed=seed)
            else:
                layers=adapter.MANAGER.layers
                assert len(layers)==18 and all(i==l.ordinal for i,l in layers.items())
                assert load(ATTEMPT/"bound.json")["native_dense_bytes"]==0
                short=ATTEMPT/"short"
                short.mkdir()
                # Shorten only the qualification output. The engine still owns
                # the actual full 262,144-token serving allocation.
                proof=row_sample(wrapper,tok,graph,dict(protocol["cases"]["aime26_01"],cap=40),3 if ROUND==2 else 1,
                                 short,protocol["sampler"])
                assert proof["graph_replays"]>=16
                receipts={}
                for i,l in layers.items():
                    p=l.packed
                    assert l.writes.item()==proof["graph_replays"]
                    assert p.codes.dtype==torch.int8 and p.scale.dtype==torch.float32 and p.high.dtype==torch.float16
                    group=l.codec.group
                    code_shape=(16,128-method.n,128) if group==128 else (16,128-method.n,4,32)
                    assert p.codes.shape==code_shape and p.high.shape==(16,method.n,128)
                    assert p.scale.shape==code_shape[:-1]+(1,)
                    receipts[i]=dict(codes_shape=list(p.codes.shape),scales_shape=list(p.scale.shape),
                                     high_shape=list(p.high.shape),basis=l.codec.basis,group=l.codec.group)
                receipt=dict(layers=receipts,chunk_end_prefill=True,decode_kernel="kda_fast_state._decode",
                             writeback_every_decode_token=True,graph_replays=proof["graph_replays"])
                def produce(case,seed,dest):
                    return row_sample(wrapper,tok,graph,case,seed,dest,protocol["sampler"])
            save(ATTEMPT/"qualified.json",dict(passed=True,actual_capacity=runner.max_total_num_tokens,
                cuda_graph=True,mode=MODE,proof=receipt),immutable=True)
            if os.environ.get("LING720_GATE_ONLY")!="1":
                run_jobs(protocol,source_sha,produce)
        finally:
            if torch.distributed.is_initialized():
                torch.distributed.destroy_process_group()

    bench.correctness_test=execute
    bench.main(settings,bench.BenchArgs(correctness_test=True,batch_size=(1,),input_len=(32,),output_len=(12,),cut_len=32))


if __name__=="__main__":
    main()
