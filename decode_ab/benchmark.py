"""Isolated, native SGLang batch-one CUDA Graph comparison for the frozen models."""
import argparse
from argparse import Namespace
from collections import defaultdict
from contextlib import nullcontext
import hashlib
import os
from pathlib import Path
from statistics import median
from types import SimpleNamespace
import time
import traceback

import numpy as np
import torch
from banks import candidate
from fold import fold_weights
import gdn_graph
import gdn_sglang
import kda_fused_audit
import runtime as kda_graph
from endpoint_protocol import ints_sha
from ling_bench import detach_temporal
from mixed import sylvester
from plans import assets, methods
from study import ROOT, KMODEL, QMODEL, digest, panel, read, save_json

HERE = Path(__file__).resolve().parent
OUT = Path(os.environ.get("DECODE_AB_OUT", str(ROOT/"run/decode_ab_20261201")))
MODELS = {
    "gdn":{"shared_qk":["H8","H_col_16","H_row_c_16","H_col_random11939","H_row_c_random11939"],
           "shared_group":["H8","H_col_16","H_row_c_16","H_col_random11939","H_row_c_random11939"],
           "packed":["H_col_16","H_row_c_16","H_col_random11939","H_row_c_random11939","DAMP16"],
           "fold_input":["DAMP16"],"fold_full":["DAMP16"]},
    "kda":{"fwht":["H8","H_row_r_16","H_row_r_random11939","H_G32_8","H_G32_16"],
           "fwht_sparse":["H8","H_row_r_16","H_row_r_random11939","H_G32_8","H_G32_16"],
           "fwht_guarded":["H8","H_row_r_16","H_row_r_random11939","H_G32_8","H_G32_16"],
           "packed":["H_row_r_16","H_row_r_random11939","H_G32_16","DAMP16"],
           "fold_input":["DAMP16","SR_G32_8"],"fold_full":["DAMP16","SR_G32_8"]}}


def parent_dir(kind):
    return ROOT if kind == "gdn" else ROOT/"cohorts/kda_176k"


def hashed_state(bank, kind):
    if kind=="gdn":
        layers={i:codec.packed for i,codec in bank.codecs.items()}
    else:
        layers=bank.values
    fields=[(f"{i}/{name}",t) for i,p in sorted(layers.items()) for name,t in vars(p).items()]
    pieces=[t.view(torch.uint8).flatten() for _,t in fields]
    flat=torch.cat(pieces).cpu().numpy()
    buf=memoryview(flat)
    pos=0
    result={}
    for (key,_),piece in zip(fields,pieces):
        end=pos+piece.numel()
        result[key]=hashlib.sha256(buf[pos:end]).hexdigest()
        pos=end
    return result


class Decoder:
    def __init__(self, wrapper, tok, kind, prefix, cap, seed=1):
        self.kind=kind
        self.pos=len(prefix)
        if kind=="gdn":
            sampler=gdn_sglang.official()
            sampler.setup_seed(seed)
            self.rng=torch.Generator(device="cuda").manual_seed(seed)
            self.warp=sampler.build_warpers()
            self.sample=sampler.sample_next
            self.batch=gdn_sglang.Batch(wrapper,tok,prefix,cap)
            logits=self.batch.extend(prefix)
            self.seen=torch.zeros_like(logits,dtype=torch.bool)
            sampled=self.sample(self.warp,logits,self.seen,self.rng)[0]
            self.stops=set(sampler.stop_ids(tok))
        else:
            assert seed==1
            self.batch=kda_fused_audit.FixedBatch(wrapper,tok,prefix)
            self.batch.req.sampling_params.max_new_tokens=cap
            sampled,logits=self.batch.extend()
            self.stops={156895}
        self.next=sampled
        self.logits=logits

    def advance(self, token):
        if self.kind=="gdn":
            feed=torch.tensor([[token]],dtype=torch.int64,device="cuda")
            self.seen.scatter_(1,feed,True)
            self.logits=self.batch.decode(feed.flatten(),self.pos)
            self.next=self.sample(self.warp,self.logits,self.seen,self.rng)[0]
        else:
            self.next,self.logits=self.batch.decode(token)
        self.pos+=1


def inspect_steps(a, cls, method, ids, forced, free, prefix=96):
    rows, raw = [], []
    with cls(a.model,method,a.fit) as bank:
        decoder=Decoder(a.wrapper,a.tok,a.kind,ids[:prefix],forced+free+32)
        for step in range(forced+free+1):
            arr=decoder.logits.detach().float().cpu().numpy().flatten()
            if not np.isfinite(arr).all():
                raise FloatingPointError((a.kind,method.label,step))
            sampled=int(decoder.next.item())
            rows.append(dict(step=step,logits=hashlib.sha256(arr).hexdigest(),sampled=sampled,
                             top1=int(np.argmax(arr)),state=hashed_state(bank,a.kind)))
            raw.append(arr)
            if step==forced+free or (step>=forced and sampled in decoder.stops):
                break
            decoder.advance(ids[prefix+step] if step<forced else sampled)
        if a.kind=="gdn":bank.check(len(rows))
    return rows,raw


def differences(ref,got,forced):
    left,lraw=ref
    right,rraw=got
    first=None
    diff_logits=diff_states=diff_sample=diff_top=0
    max_abs=max_rel=0.
    for i in range(forced+1):
        x,y=left[i],right[i]
        layers=[k for k in x["state"] if x["state"][k]!=y["state"][k]]
        delta=x["logits"]!=y["logits"]
        diff_states+=bool(layers)
        diff_logits+=delta
        diff_sample+=x["sampled"]!=y["sampled"]
        diff_top+=x["top1"]!=y["top1"]
        if delta:
            d=lraw[i]-rraw[i]
            max_abs=max(max_abs,float(np.abs(d).max()))
            max_rel=max(max_rel,float(np.linalg.norm(d)/max(float(np.linalg.norm(lraw[i])),1e-16)))
        if first is None and (layers or delta):
            first=dict(step=i,fields=layers,logits_differ=delta)
    free_a=[r["sampled"] for r in left[forced:]]
    free_b=[r["sampled"] for r in right[forced:]]
    return dict(forced_positions=forced+1,first=first,state_differences=diff_states,
                logits_differences=diff_logits,sampled_differences=diff_sample,
                top1_differences=diff_top,max_logit_abs=max_abs,max_relative_l2=max_rel,
                free_tokens_equal=free_a==free_b,reference_free=free_a,candidate_free=free_b,
                exact_all_positions=left==right)


def variants(a, label):
    for feature, labels in MODELS[a.kind].items():
        if label in labels:
            yield feature,candidate(a.base,a.kind,feature),{"fold_input":1,"fold_full":2}.get(feature,0)


def audit(a, only=None):
    dest=OUT/a.kind/"replay"
    for doc,n in zip([d for d in panel() if d["role"]=="holdout"][:2],(32,24)):
        ids=a.tok(doc["text"],add_special_tokens=False).input_ids
        assert len(ids)>=96+n
        for label in a.labels:
            selected=[v for v in variants(a,label) if only is None or (v[0],label) in only]
            if not selected:
                continue
            method=a.methods[label]
            target=dest/doc["id"]/label
            baseline=inspect_steps(a,a.base,method,ids,n,16)
            anchor=dict(document_sha256=doc["sha"],ids_sha256=ints_sha(ids[:96+n]),forced_steps=n,rows=baseline[0])
            if (target/"reference.json").is_file():
                if read(target/"reference.json") != anchor:
                    save_json(target/"reference.repeat_mismatch.json",anchor)
                    raise RuntimeError("Fresh reference diverged from the first held-out reference: "+str(target))
            else:
                save_json(target/"reference.json",anchor)
            for feature,cls,fold in selected:
                try:
                    with fold_weights(a.wrapper.torch_runner,a.fit,a.kind,fold):
                        got=inspect_steps(a,cls,method,ids,n,16)
                except (RuntimeError, AssertionError, ValueError, AttributeError) as exc:
                    save_json(target/(feature+".error.json"),dict(error=repr(exc),trace=traceback.format_exc()))
                    print("replay error",label,feature,repr(exc),flush=True)
                    if isinstance(exc,torch.OutOfMemoryError):
                        torch.cuda.empty_cache()
                    continue
                row=differences(baseline,got,n)
                save_json(target/(feature+".json"),dict(compare=row,rows=got[0],
                          reference_sha256=digest(target/"reference.json")))
                print("replay",a.kind,label,feature,row["exact_all_positions"],row["first"] and row["first"]["step"],flush=True)


def time_one(a, cls, method, ids, prefix, steps):
    if a.kind=="gdn":
        return gdn_graph.fixed(a.wrapper,a.tok,a.model,a.fit,method,cls,ids,prefix,steps,1,timing=True)
    return kda_fused_audit.timed(a.wrapper,a.tok,a.model,a.fit,method,cls,ids,prefix,8,steps)


def endpoints(kind):
    if kind=="gdn":return ROOT/"run/gdn_sglang"
    return ROOT/"cohorts/kda_176k/run/kda"


def get_anchor(kind):
    root=endpoints(kind)
    cases=read(root/"endpoint_protocol.json")["cases"]
    for valid in sorted((root/"endpoints/formal").glob("*/*/*/validated.json")):
        seal=read(valid)
        if seal["token_count"]<49400:continue
        rfile=valid.with_name("result.json")
        assert digest(rfile)==seal["sha256"]
        r=read(rfile)
        ids=cases[seal["sample"]]["ids"]
        assert ints_sha(ids)==r["prompt_sha256_int64le"] and ints_sha(r["output_ids"])==r["token_sha256_int64le"]
        return ids+r["output_ids"],dict(unit=str(valid.parent.relative_to(root)),sha256=seal["sha256"])
    raise RuntimeError("Missing validated long token stream")


def paired_runs(a, cls, method, ids, prefix, steps, rounds, fold, chunk):
    from long_prefix import chunked_bank
    runs=[]
    for i in range(rounds):
        for variant in (("reference","candidate") if i%2==0 else ("candidate","reference")):
            c=a.base if variant=="reference" else cls
            if chunk:
                c=chunked_bank(c,a.kind,chunk)
            with fold_weights(a.wrapper.torch_runner,a.fit,a.kind,fold if variant=="candidate" else 0):
                result=time_one(a,c,method,ids,prefix,steps)
            runs.append(dict(pair=i,engine=variant,**result))
    return runs


def check_chunking(a, ids):
    from long_prefix import chunked_bank
    cls=chunked_bank(a.base,a.kind,512)
    args=(a.methods["H8"],ids,8,0)
    base=inspect_steps(a,a.base,*args,prefix=1024)
    split=inspect_steps(a,cls,*args,prefix=1024)
    row=differences(base,split,8)
    save_json(OUT/a.kind/"chunk_prefill_control.json",dict(compare=row,whole=base[0],chunked=split[0],
              prefix=1024,chunk=512,ids_sha256=ints_sha(ids[:1032])))
    if row["max_relative_l2"]>.02:
        raise RuntimeError("Long-prefix warm-up differed from native one-piece prefill; see chunk_prefill_control.json")


def profile(a,prefix,rounds,only=None):
    target=OUT/a.kind/("speed_"+str(prefix))
    ids,anchor=get_anchor(a.kind)
    steps=64 if prefix<10000 else 96
    chunk=0
    assert len(ids)>=prefix+steps+8
    for label in a.labels:
        method=a.methods[label]
        for feature,cls,fold in variants(a,label):
            if only is not None and (feature,label) not in only:continue
            file=target/(feature+"__"+label+".json")
            errors=list((OUT/a.kind/"replay").glob("*/"+label+"/"+feature+".error.json"))
            if errors:
                print("skip failed implementation",label,feature,flush=True)
                continue
            try:
                runs=paired_runs(a,cls,method,ids,prefix,steps,rounds,fold,chunk)
            except RuntimeError as exc:
                if os.environ.get("DECODE_AB_NATIVE_PREFILL_ONLY")=="1" or prefix<49152 or chunk or not (isinstance(exc,torch.OutOfMemoryError) or "out of memory" in str(exc).lower()):
                    raise
                save_json(OUT/a.kind/"one_piece_prefill_oom.json",dict(prefix=prefix,config=label,feature=feature,error=repr(exc)))
                runs=None
            if runs is None:
                import gc
                gc.collect();torch.cuda.empty_cache()
                check_chunking(a,ids)
                chunk=2048
                runs=paired_runs(a,cls,method,ids,prefix,steps,rounds,fold,chunk)
            med={engine:median(r["tokens_per_second"] for r in runs if r["engine"]==engine)
                 for engine in ("reference","candidate")}
            ratios=[next(r["tokens_per_second"] for r in runs if r["pair"]==i and r["engine"]=="candidate") /
                    next(r["tokens_per_second"] for r in runs if r["pair"]==i and r["engine"]=="reference")
                    for i in range(rounds)]
            row=dict(prefix=prefix,prefill_chunk_size=chunk or prefix,input=anchor,ids_sha256=ints_sha(ids[:prefix+steps+8]),runs=runs,median=med,
                     paired_speedup=ratios,median_paired=median(ratios),
                     final_logits_same=len({r["final_logits"] for r in runs})==1,
                     sampled_same=len({r["sampled"] for r in runs})==1)
            save_json(file,row)
            print("timed",a.kind,feature,label,prefix,med,ratios,flush=True)


def read_pairs(text):
    return {tuple(k.split("/")) for k in text.split(",")} if text else None


def main(opt):
    import sglang
    import sglang.benchmark.one_batch as bench
    from sglang.srt.runtime_context import publish
    from sglang.srt.server_args import ServerArgs
    kind=opt.kind
    base=parent_dir(kind)/("run/"+kind+"_cuda_graph/qualification/runtime.json")
    source=read(base)
    argv=list(source["args" if kind=="gdn" else "common_server_args"])
    if kind=="kda":argv+=["--model-path",str(KMODEL),"--host","127.0.0.1"]
    if "--port" in argv:argv[argv.index("--port")+1]="32682"
    else:argv+=["--port","32682"]
    if opt.pool:
        argv[argv.index("--max-total-tokens")+1]=str(opt.pool)
    parser=argparse.ArgumentParser()
    ServerArgs.add_cli_args(parser)
    args=ServerArgs.from_cli_args(parser.parse_args(argv))
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False

    @torch.inference_mode()
    def run(args,ports,bench_args,gpu_id,tp_rank):
        assert gpu_id==tp_rank==0
        publish(args,role="scheduler")
        bench.initialize_moe_config();bench.initialize_fp8_gemm_config();bench.initialize_fp4_gemm_config()
        with gdn_graph.defer_capture():wrapper,tok=bench.load_model(args,ports,gpu_id,tp_rank)
        runner=wrapper.torch_runner
        heads=32 if kind=="gdn" else 16
        if kind=="gdn":runner.sample=lambda *a,**kw:None
        pool=detach_temporal(runner.req_to_token_pool.mamba_pool,heads)
        fit=assets(kind)
        model=SimpleNamespace(layers=sorted(fit),heads=heads,shape=(heads,128,128),
                              H=sylvester(128,"cuda"),graph_wrapper=wrapper)
        labels=sorted(set(x for v in MODELS[kind].values() for x in v))
        a=Namespace(wrapper=wrapper,tok=tok,model=model,fit=fit,kind=kind,labels=labels,
                    methods=methods(kind),base=gdn_graph.GraphBank if kind=="gdn" else kda_graph.GraphBank)
        origin=Path(source.get("checkpoint",str(QMODEL if kind=="gdn" else KMODEL)))
        expected_checkpoint=QMODEL if kind=="gdn" else KMODEL
        assert origin.samefile(expected_checkpoint)
        config_digest=digest(origin/"config.json")
        assert config_digest==source["config_sha256" if kind=="gdn" else "model_config_sha256"]
        idx=digest(origin/"model.safetensors.index.json")
        assert idx==source["weight_index_sha256" if kind=="gdn" else "model_index_sha256"]
        from kda_candidate import __file__ as kc
        from gdn_candidate import __file__ as gc
        sfiles=[Path(kc),Path(gc),HERE/"fold.py",HERE/"banks.py",Path(__file__),ROOT/(kind+"_fast_state.py")]
        if a.kind=="kda" and Path(kc).with_name("kda_sparse_candidate.py").is_file():
            sfiles.append(Path(kc).with_name("kda_sparse_candidate.py"))
        if a.kind=="gdn" and Path(gc).with_name("gdn_group_candidate.py").is_file():
            sfiles.append(Path(gc).with_name("gdn_group_candidate.py"))
        save_json(OUT/kind/(opt.action+"_runtime.json"),dict(args=argv,gpu=torch.cuda.get_device_name(),
            uuid=str(torch.cuda.get_device_properties(0).uuid),runtime_source=str(base),
            runtime_sha256=digest(base),hashes={p.name:digest(p) for p in sfiles},sglang=sglang.__version__,
            torch=torch.__version__,pool=pool,max_total_tokens=runner.max_total_num_tokens,checkpoint=str(origin),
            config_sha256=config_digest,weight_index_sha256=idx,gpu_bytes=torch.cuda.get_device_properties(0).total_memory,
            mask_sha256=digest(ROOT/"run"/kind/"fit/masks_frozen.json"),layers=model.layers))
        try:
            if opt.action in ("long","answer"):
                from sr_diagnosis import diagnose
                diagnosis=OUT/kind/"sr_first_layer.json"
                try:
                    diagnose(a,Decoder,diagnosis)
                except (RuntimeError,ValueError,AssertionError) as exc:
                    save_json(diagnosis.with_suffix(".error.json"),dict(error=repr(exc),trace=traceback.format_exc()))
            if opt.action in ("short","replay"):audit(a,read_pairs(opt.pairs))
            if opt.action in ("short","speed","long"):
                chosen=read_pairs(opt.pairs)
                if opt.action=="long" and opt.qualify_extra:
                    name,artifact=("fwht_sparse","sparse_layer_timing.json") if kind=="kda" else ("shared_group","grouped_layer_timing.json")
                    fp=OUT/kind/artifact
                    fixture=read(fp) if fp.exists() else {}
                    extra={(name,label) for label in MODELS[kind][name]
                           if fixture.get("rows",{}).get(name+"/"+label,{}).get("changed_steps")==0}
                    if extra:
                        audit(a,extra)
                        profile(a,4096,4,extra)
                        from select_trials import select
                        corroborate={tuple(s.split("/")) for s in select(OUT,kind)["long"] if s.startswith(name+"/")}
                        if chosen is not None:chosen=chosen | corroborate
                prefix=int(os.environ.get("DECODE_AB_TIMING_PREFIX",49152)) if opt.action=="long" else 4096
                profile(a,prefix,opt.rounds,chosen)
            if opt.action=="answer":
                from task_answer import confirm
                confirm(a,read_pairs(opt.pairs),OUT)
        finally:
            if torch.distributed.is_initialized():torch.distributed.destroy_process_group()
    bench.correctness_test=run
    bench.main(args,bench.BenchArgs(correctness_test=True,batch_size=(1,),input_len=(32,),output_len=(12,),cut_len=32))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("kind",choices=MODELS)
    parser.add_argument("action",choices=("short","replay","speed","long","answer"))
    parser.add_argument("--rounds",type=int,default=4)
    parser.add_argument("--pool",type=int)
    parser.add_argument("--pairs")
    parser.add_argument("--qualify-extra","--qualify-sparse",action="store_true")
    main(parser.parse_args())
