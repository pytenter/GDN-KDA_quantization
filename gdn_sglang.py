"""Single-request Qwen endpoint on SGLang with the pinned generator and physical mixed state."""
import argparse
from array import array
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
import os
import time
from types import SimpleNamespace
from unittest.mock import patch

import torch
from endpoint_protocol import ints_sha, content_sha
from generate import define_jobs, definition, generate_verified
from gdn_fast_state import LayerState
from gdn_real_audit import model_check, question_readouts
from gdn_speed_fixture import DEST, LABELS, STEPS, WARM, fixture, measure, official, sampler_test
from ling_bench import detach_temporal
from mixed import sylvester
from plans import assets, build, methods
from study import ROOT, QMODEL, digest, read, save_json

BASE = ROOT / "run/gdn_sglang"
SOURCE = ROOT / "run/gdn"


class RequestBank:
    def __init__(self, model, method, fit):
        self.layers = model.layers
        self.full = method.storage == "fp32"
        parts, sr = build(model, method, fit)
        self.codecs = {} if self.full else {
            i:LayerState(parts[i], method.basis, model.H, sr.get(i)) for i in self.layers}
        self.fp = {}
        self.writes, self.reads = Counter(), Counter()
        self.stack = ExitStack()
        self.layer = None
        self.index = torch.zeros(1, dtype=torch.int64, device="cuda")

    def hook(self, name, native, dispatcher, kw):
        i = self.layer
        assert i in self.layers and kw["ssm_states"].numel()==0 and kw["cache_indices"].numel()==1
        if name=="extend":
            assert not self.writes[i] and kw["q"].shape[0]==1
            physical = torch.zeros((1,32,128,128), dtype=torch.float32, device="cuda")
            kw.update(ssm_states=physical, cache_indices=self.index)
            result = native(dispatcher, **kw)
            if self.full:
                self.fp[i] = physical
            else:
                self.codecs[i].prefill(physical)
            self.writes[i] += 1
            return result
        assert name=="packed_decode" and self.writes[i]>=1 and kw["num_v_heads"]==32
        assert kw["head_v_dim"]==128 and kw["scale"]==128**-.5
        assert all(kw.get(k) is None for k in ("replayssm_d","replayssm_k","replayssm_g","replayssm_write_pos"))
        if self.full:
            kw.update(ssm_states=self.fp[i],cache_indices=self.index)
            result=native(dispatcher,**kw)
        else:
            result=self.codecs[i].decode(kw["mixed_qkv"],kw["a"],kw["b"],kw["A_log"],kw["dt_bias"])
        self.reads[i] += 1
        self.writes[i] += 1
        return result

    def __enter__(self):
        from sglang.srt.layers.attention.linear.gdn_backend import GDNAttnBackend, GDNKernelDispatcher
        for name in ("forward_decode","forward_extend"):
            fn=getattr(GDNAttnBackend,name)
            def outer(backend,layer,*args,_fn=fn,**kw):
                self.layer=int(layer.layer_id)
                return _fn(backend,layer,*args,**kw)
            self.stack.enter_context(patch.object(GDNAttnBackend,name,outer))
        for name in ("extend","packed_decode","decode"):
            fn=getattr(GDNKernelDispatcher,name)
            def hook(dispatcher,*args,_name=name,_fn=fn,**kw):
                assert not args
                return self.hook(_name,_fn,dispatcher,kw)
            self.stack.enter_context(patch.object(GDNKernelDispatcher,name,hook))
        return self

    def __exit__(self,*exc):
        self.stack.close()

    def check(self, steps):
        assert all((self.writes[i],self.reads[i])==(steps,steps-1) for i in self.layers)
        if self.full:
            return {"dense_fp32":self.fp[self.layers[0]].untyped_storage().nbytes()}
        return self.codecs[self.layers[0]].packed.memory()


class Batch:
    def __init__(self, wrapper, tok, ids, cap):
        from sglang.srt.sampling.sampling_params import SamplingParams
        from sglang.srt.managers.schedule_batch import Req
        wrapper.clear()
        for conv in wrapper.torch_runner.req_to_token_pool.mamba_pool.mamba_cache.conv:
            conv.zero_()
        self.wrapper = wrapper
        sp = SamplingParams(temperature=1.,top_k=20,top_p=.95,max_new_tokens=cap)
        sp.normalize(tok)
        self.req = Req(rid="gdn-single", origin_input_text="",origin_input_ids=array("q",ids),
                       sampling_params=sp,return_logprob=False,eos_token_ids=official().stop_ids(tok),
                       vocab_size=wrapper.torch_runner.model_config.vocab_size)
        self.req.tokenizer=tok
        self.req.full_untruncated_fill_ids=self.req.origin_input_ids
        self.req.set_extend_range(0,len(ids))

    def extend(self, ids):
        assert len(ids)==len(self.req.origin_input_ids)
        _,logits,self.batch=self.wrapper.extend([self.req])
        return logits

    def decode(self, token, pos):
        _,logits=self.wrapper.decode(token,self.batch)
        return logits


def arguments(protocol):
    context = max(len(row["ids"])+row["cap"] for row in protocol["cases"].values())
    context = ((context+255)//256)*256
    return ["--model-path",str(QMODEL),"--language-only","--tp-size","1","--dtype","bfloat16",
            "--device","cuda","--context-length",str(context),"--max-total-tokens",str(context),
            "--mem-fraction-static","0.94","--sampling-backend","pytorch","--attention-backend","triton",
            "--linear-attn-backend","triton","--disable-cuda-graph","--disable-radix-cache",
            "--mamba-radix-cache-strategy","no_buffer","--mamba-ssm-dtype","float32",
            "--max-running-requests","1","--host","127.0.0.1","--port","32518"]


def main(action, selected=None, questions=None, seeds=None):
    assert torch.cuda.device_count()==1 and "ea000001" in str(torch.cuda.get_device_properties(0).uuid)
    import sglang
    import sglang.benchmark.one_batch as bench
    from sglang.srt.server_args import ServerArgs
    from sglang.srt.runtime_context import publish
    protocol=definition("gdn")
    BASE.mkdir(parents=True,exist_ok=True)
    protocol_file=BASE/"endpoint_protocol.json"
    if not protocol_file.exists():save_json(protocol_file,protocol)
    assert digest(protocol_file)==digest(SOURCE/"endpoint_protocol.json")
    cli=argparse.ArgumentParser()
    ServerArgs.add_cli_args(cli)
    argv=arguments(protocol)
    args=ServerArgs.from_cli_args(cli.parse_args(argv))
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    sampler=official()

    def run(args,ports,bench_args,gpu_id,tp_rank):
        assert gpu_id==tp_rank==0
        publish(args,role="scheduler")
        bench.initialize_moe_config();bench.initialize_fp8_gemm_config();bench.initialize_fp4_gemm_config()
        wrapper,tok=bench.load_model(args,ports,gpu_id,tp_rank)
        runner=wrapper.torch_runner
        assert runner.max_total_num_tokens>=max(len(c["ids"])+c["cap"] for c in protocol["cases"].values())
        fit=assets("gdn")
        model=SimpleNamespace(layers=sorted(fit),heads=32,shape=(32,128,128),H=sylvester(128,"cuda"))
        assert len(model.layers)==24
        # one_batch always calls sample before returning logits. Bypass only that
        # method so we see the original, unwarped next-token logits exactly once.
        runner.sample=lambda *args,**kwargs: None
        pool=runner.req_to_token_pool.mamba_pool
        if action=="qualify":
            doc,ids=fixture(tok)
            batch=Batch(wrapper,tok,ids[:96],256)
            with torch.inference_mode():
                native_metrics,native_logits=measure(batch.extend,batch.decode,ids)
            del batch
        audit=detach_temporal(pool,heads=32)
        sources=[Path(__file__),ROOT/"gdn_fast_state.py",ROOT/"gdn_sglang.sh",ROOT/"gdn_real_audit.py",
                 ROOT/"mixed.py", ROOT/"plans.py", ROOT/"generate.py", ROOT/"gdn_speed_fixture.py",
                 Path(bench.__file__).resolve().parents[1]/"srt/layers/attention/linear/gdn_backend.py"]
        runtime=dict(engine="SGLang",sglang=sglang.__version__,torch=torch.__version__,gpu=os.environ["CUDA_VISIBLE_DEVICES"],
                     device=torch.cuda.get_device_name(),checkpoint=str(QMODEL),config_sha256=digest(QMODEL/"config.json"),
                     weight_index_sha256=digest(QMODEL/"model.safetensors.index.json"),pool=audit,args=argv,
                     actual_max_tokens=runner.max_total_num_tokens,source_sha256={p.name:digest(p) for p in sources},
                     protocol_sha256=digest(protocol_file),sampler_sha256=protocol["sampler"]["source_sha256"],
                     masks_sha256=protocol["frozen_masks"])
        runtime["backend_id"]=content_sha({k:v for k,v in runtime.items() if k not in ("pool","actual_max_tokens")})
        plans=methods("gdn")
        def produce(row,label,seed,cap,unit):
            sampler.setup_seed(seed)
            rng=torch.Generator(device="cuda").manual_seed(seed)
            warpers=sampler.build_warpers()
            stops=sampler.stop_ids(tok)
            ids=row["ids"];start=time.perf_counter();tokens=[]
            with torch.inference_mode(),RequestBank(model,plans[label],fit) as bank:
                batch=Batch(wrapper,tok,ids,cap)
                logits=batch.extend(ids)
                seen=torch.zeros_like(logits,dtype=torch.bool)
                while True:
                    if not torch.isfinite(logits).all():raise FloatingPointError((label,len(tokens)))
                    token,_=sampler.sample_next(warpers,logits,seen,rng)
                    seen.scatter_(1,token,True)
                    word=int(token.item())
                    tokens.append(word)
                    if len(tokens)%256==0:
                        save_json(unit/"progress.json",dict(tokens=len(tokens),elapsed=time.perf_counter()-start))
                    if word in stops or len(tokens)==cap:break
                    logits=batch.decode(token.flatten(),len(ids)+len(tokens)-1)
                assert int(batch.batch.seq_lens_cpu[0])==len(ids)+len(tokens)-1
                memory=bank.check(len(tokens))
            return dict(output_ids=tokens,token_sha256_int64le=ints_sha(tokens),stop_ids=sorted(stops),
                        end="eos" if tokens[-1] in stops else "length",raw_text=tok.decode(tokens,skip_special_tokens=True),
                        raw_text_with_special=tok.decode(tokens,skip_special_tokens=False),
                        writes_per_layer=len(tokens),next_reads_per_layer=len(tokens)-1,actual_state_tensors_one_layer=memory,
                        elapsed_seconds=time.perf_counter()-start,prefill_write_policy="one native chunk then basis map at commit")

        try:
            if action=="qualify":
                old=read(DEST/"hf_speed.json")
                assert old["ids_sha"]==ints_sha(ids) and old["document"]==doc
                sampler_match=(old["sampler_fixture"]==sampler_test())
                info=dict(runtime=runtime,document=doc,ids_sha=ints_sha(ids),native_fp=native_metrics,
                          sampler_fixture_match=sampler_match,methods={})
                assert sampler_match, "Seeded original sampler differs across runtimes"
                for label in LABELS:
                    batch=Batch(wrapper,tok,ids[:96],256)
                    with torch.inference_mode(),RequestBank(model,plans[label],fit) as bank:
                        metrics,logits=measure(batch.extend,batch.decode,ids)
                        metrics["persistent_one_layer"]=bank.check(1+WARM+STEPS)
                    if label=="FP":
                        assert torch.equal(logits,native_logits), (logits-native_logits).abs().max()
                        info["fp_native_logits_byte_identical"]=True
                    original=torch.load(DEST/("hf_"+label+".pt"),map_location="cpu",weights_only=True)
                    assert torch.isfinite(logits).all()
                    metrics.update(hf_tokens_per_second=old["methods"][label]["tokens_per_second"],
                                   hf_speedup=metrics["tokens_per_second"]/old["methods"][label]["tokens_per_second"],
                                   hf_relative_l2_by_position=((logits-original).norm(dim=-1)/original.norm(dim=-1)).tolist(),
                                   hf_argmax_agreement=(logits.argmax(1)==original.argmax(1)).tolist())
                    info["methods"][label]=metrics
                    save_json(DEST/"sglang_speed.json",info)
                    print("SGLang verification",label,metrics,flush=True)
                assert all(info["methods"][s]["hf_speedup"]>1 for s in ("H8","H_col_16","H_row_c_16"))
                assert len(read(DEST/"kernel_cuda.json")["rows"])==12
                audits=model_check(wrapper,tok,ids,model,plans,fit,RequestBank,Batch)
                save_json(DEST/"actual_layer_checks.json",dict(backend_id=runtime["backend_id"],methods=audits))
                save_json(DEST/"qualified.json",dict(backend_id=runtime["backend_id"],
                          benchmark_sha256=digest(DEST/"sglang_speed.json"),codec_sha256=digest(DEST/"kernel_cuda.json"),
                          actual_layers_sha256=digest(DEST/"actual_layer_checks.json")))
            else:
                assert read(DEST/"qualified.json")["backend_id"]==runtime["backend_id"]
                if action=="readouts":
                    question_readouts(BASE,wrapper,tok,model,plans,fit,RequestBank,Batch)
                    return
                if action=="formal":
                    for row,label,seed in define_jobs("gdn",protocol,"smoke",None,None,None):
                        d=BASE/"endpoints/smoke"/row["id"]/str(seed)/label
                        assert read(d/"validated.json")["sha256"]==digest(d/"result.json")
                        assert read(d/"result.json")["runtime"]["backend_id"]==runtime["backend_id"]
                tasks=list(define_jobs("gdn",protocol,action,selected,questions,seeds))
                generate_verified("gdn",action,tasks,runtime,produce,output_base=BASE)
        finally:
            if torch.distributed.is_initialized():torch.distributed.destroy_process_group()
    bench.correctness_test=run
    bench.main(args,bench.BenchArgs(correctness_test=True,batch_size=(1,),input_len=(32,),output_len=(12,),cut_len=32))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("qualify","smoke","formal","readouts"))
    p.add_argument("--methods",nargs="+");p.add_argument("--questions",nargs="+",type=int);p.add_argument("--seeds",nargs="+",type=int)
    opt=p.parse_args()
    main(opt.action,opt.methods,opt.questions,opt.seeds)
