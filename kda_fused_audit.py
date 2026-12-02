"""Paired exact-state and end-to-end comparisons inside one loaded, production-size Ling model."""
from array import array
from collections import Counter
import hashlib
import random
from statistics import median
import time

import numpy as np
import torch
from endpoint_protocol import FORMAL,ints_sha
from kda_fast_state import CompactLayer,FusedBank
from kda_kernel_check import copy_packed,QUAL
from ling_bench import RequestBank
from mixed import Packed
from plans import methods
from study import ROOT,digest,panel,read,save_json


def tensor_sha(x):
    buf=x.detach().contiguous().view(torch.uint8).cpu().numpy()
    return hashlib.sha256(buf).hexdigest()


def state_sha(bank):
    out={}
    for i,v in bank.values.items():
        parts=vars(v) if isinstance(v,Packed) else {"fp32":v}
        out[str(i)]={k:tensor_sha(t) for k,t in parts.items()}
    return out


class FixedBatch:
    def __init__(self,wrapper,tok,ids):
        from sglang.srt.managers.schedule_batch import Req
        from sglang.srt.sampling.sampling_params import SamplingParams
        self.wrapper=wrapper
        wrapper.clear()
        for conv in wrapper.torch_runner.req_to_token_pool.mamba_pool.mamba_cache.conv:
            conv.zero_()
        random.seed(1);np.random.seed(1);torch.manual_seed(1);torch.cuda.manual_seed_all(1)
        sp=SamplingParams(temperature=1.,top_p=.95,top_k=20,repetition_penalty=1.,sampling_seed=1,max_new_tokens=1024)
        sp.normalize(tok)
        self.req=Req(rid="kda-fused-fixed",origin_input_text="",origin_input_ids=array("q",ids),sampling_params=sp,
                     return_logprob=True,eos_token_ids={156895},vocab_size=157184)
        self.req.tokenizer=tok
        self.req.full_untruncated_fill_ids=self.req.origin_input_ids
        self.req.logprob_start_len=-1
        self.req.set_extend_range(0,len(ids))

    def extend(self):
        sampled,logits,self.batch=self.wrapper.extend([self.req])
        assert int(self.batch.sampling_info.sampling_seed.item())==1
        return sampled,logits

    def decode(self,token,check_finish=False):
        self.req.output_ids.append(token)
        if check_finish:
            self.req.update_finish_state()
            if self.req.finished():raise ValueError("A forced timing prefix reached a stop condition")
        feed=torch.tensor([token],dtype=torch.int64,device="cuda")
        return self.wrapper.decode(feed,self.batch)


class ShadowBank(RequestBank):
    """The original bank drives the model. The candidate sees its exact pre-step state and inputs."""
    def __init__(self,model,method,fit):
        super().__init__(model,method,fit)
        self.method=method.label
        self.compact={i:CompactLayer(self.parts[i],self.basis[i]) for i in model.layers}
        self.checked=Counter()

    def hook(self,name,fn,dispatcher,kw):
        if name!="packed_decode":return super().hook(name,fn,dispatcher,kw)
        layer=self.layer
        p=copy_packed(self.values[layer])
        result=self.compact[layer].step(p,kw)
        raw={k:kw[k] for k in ("mixed_qkv","a","b","A_log","dt_bias","lower_bound","scale","head_v_dim","num_v_heads")}
        old_saved=self.values[layer]
        expected=super().hook(name,fn,dispatcher,kw)
        pairs=[("readout",result,expected)]+[(k,getattr(p,k),getattr(self.values[layer],k)) for k in vars(p)]
        for name,x,y in pairs:
            if not torch.equal(x,y):
                fail=dict(method=self.method,layer=layer,decode=self.checked[layer]+1,field=name,
                          different=int((x!=y).sum()),total=x.numel(),max_abs=float((x.float()-y.float()).abs().max()))
                save_json(QUAL/"shadow_first_difference.json",fail)
                torch.save(dict(before={k:v.cpu() for k,v in vars(old_saved).items()},
                    inputs={k:v.cpu() if torch.is_tensor(v) else v for k,v in raw.items()},
                    expected={k:v.cpu() for k,v in vars(self.values[layer]).items()},readout=expected.cpu()),
                    QUAL/"shadow_first_difference.pt")
                raise ValueError(fail)
        self.checked[layer]+=1
        return expected


def trajectory(wrapper,tok,model,fit,method,cls,ids,steps):
    with cls(model,method,fit) as bank:
        batch=FixedBatch(wrapper,tok,ids[:96])
        sampled,logits=batch.extend()
        rows=[]
        for i in range(steps+1):
            if not torch.isfinite(logits).all():
                raise FloatingPointError((cls.__name__,method.label,i,logits.shape,
                                          int(logits.isnan().sum()),int(logits.isinf().sum())))
            row=dict(step=i,logits=tensor_sha(logits),sampled=int(sampled.item()),top1=int(logits.argmax().item()))
            if i in (0,1,16,steps):row["saved_by_layer"]=state_sha(bank)
            rows.append(row)
            if i<steps:sampled,logits=batch.decode(ids[96+i])
        assert set(bank.writes)==set(model.layers)
        assert all(bank.writes[i]==1+steps and bank.reads[i]==steps for i in model.layers)
        return rows


def timed(wrapper,tok,model,fit,method,cls,ids,prefix,warm,steps):
    with cls(model,method,fit) as bank:
        batch=FixedBatch(wrapper,tok,ids[:prefix])
        batch.extend()
        for token in ids[prefix:prefix+warm]:batch.decode(token,check_finish=True)
        window=ids[prefix+warm:prefix+warm+steps]
        assert len(window)==steps
        a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        start=time.perf_counter()
        a.record()
        for token in window:
            sampled,logits=batch.decode(token,check_finish=True)
            if not torch.isfinite(logits).all():raise FloatingPointError("nonfinite timed logits")
            sampled.item()  # Match per-token host materialization in the formal runner.
        b.record()
        torch.cuda.synchronize()
        wall=time.perf_counter()-start
        assert all(bank.reads[i]==warm+steps for i in model.layers)
        return dict(steps=steps,wall_seconds=wall,tokens_per_second=steps/wall,cuda_ms=a.elapsed_time(b),
                    final_logits=tensor_sha(logits),sampled=int(sampled.item()))


@torch.inference_mode()
def qualify(wrapper,tok,model,fit,runtime):
    assert str(torch.cuda.get_device_properties(0).uuid).removeprefix("GPU-")=="ea000002-0000-4000-8000-000000000002"
    fixture=read(QUAL/"fixture.json")
    assert fixture["pass_gate"] and fixture["source"]==digest(ROOT/"kda_fast_state.py")
    docs=[d for d in panel() if d["role"]=="holdout"][:2]
    anchors=[]
    for d in docs:
        ids=tok(d["text"],add_special_tokens=False).input_ids[:416]
        record=read(ROOT/"run/kda/reference"/(d["id"]+".json"))
        assert record["document_sha256"]==d["sha"]
        assert np.asarray(ids,dtype="<i4").size==416 and hashlib.sha256(np.asarray(ids,dtype="<i4").tobytes()).hexdigest()==record["input_ids_sha256"]
        anchors.append(ids)
    labels=FORMAL["kda"]
    plans=methods("kda")
    replay={}
    for di,(doc,ids) in enumerate(zip(docs,anchors)):
        for label in labels if di==0 else ("H_row_r_16","H_G32_16","DAMP16"):
            method=plans[label]
            if di==0 and not method.storage=="fp32":
                with ShadowBank(model,method,fit) as bank:
                    b=FixedBatch(wrapper,tok,ids[:96]);b.extend()
                    for value in ids[96:100]:b.decode(value)
                    assert len(bank.checked)==len(model.layers) and set(bank.checked.values())=={4}
            steps=64 if di==0 else 32
            old=trajectory(wrapper,tok,model,fit,method,RequestBank,ids,steps)
            new=trajectory(wrapper,tok,model,fit,method,FusedBank,ids,steps)
            key=doc["id"]+"/"+label
            replay[key]=dict(document=doc["id"],input_ids_sha256=ints_sha(ids[:96+steps]),steps=steps,
                             native=old,fused=new,identical=old==new)
            save_json(QUAL/"token_replay.json",dict(runtime=runtime,rows=replay))
            if old!=new:
                j=next(i for i,(a,b) in enumerate(zip(old,new)) if a!=b)
                fields=[k for k in old[j] if old[j][k]!=new[j][k]]
                raise ValueError(("fixed token trajectory diverged",key,j,fields))
            print("fixed tokens identical",key,steps,flush=True)
    short=anchors[0]
    closed=ROOT/"run/kda/endpoints/formal/aime26_11/1/H8"
    cert=read(closed/"validated.json")
    assert cert["sha256"]==digest(closed/"result.json")
    data=read(closed/"result.json")
    long=read(ROOT/"run/kda/endpoint_protocol.json")["cases"]["aime26_11"]["ids"]+data["output_ids"]
    runs={}
    for prefix,ids,subset in [(96,short,labels),(4096,long,("H_row_r_16","DAMP16"))]:
        for label in subset:
            times={"original":[],"fused":[]}
            order=("original","fused","fused","original")
            for name in order:
                btype=RequestBank if name=="original" else FusedBank
                times[name].append(timed(wrapper,tok,model,fit,plans[label],btype,ids,prefix,16,64))
            values=times["original"]+times["fused"]
            assert len({t["final_logits"] for t in values})==len({t["sampled"] for t in values})==1
            med={k:median(t["tokens_per_second"] for t in v) for k,v in times.items()}
            key=f"{prefix}/{label}"
            runs[key]=dict(prefix=prefix,warm=16,length=64,order=order,input_ids_sha256=ints_sha(ids[:prefix+80]),
                           runs=times,median_tps=med,speedup=med["fused"]/med["original"])
            save_json(QUAL/"speed.json",dict(runtime=runtime,methods=runs,
                measurement="batch-one full-model decode wall time with ready weights; forced tokens, native sampler, finish check, logits finite check, host token materialization and synchronization; excludes load, prefill and warmup"))
            print("timed",key,med,runs[key]["speedup"],flush=True)
    for key,entry in runs.items():
        if not key.endswith("/FP") and entry["speedup"]<=1:
            raise RuntimeError(("no measured end-to-end speedup",key,entry["median_tps"]))
    save_json(QUAL/"qualified.json",dict(backend_id=runtime["backend_id"],gpu=runtime["gpu"],
        protocol_sha256=digest(ROOT/"run/kda/endpoint_protocol.json"),fixture_sha256=digest(QUAL/"fixture.json"),
        token_replay_sha256=digest(QUAL/"token_replay.json"),speed_sha256=digest(QUAL/"speed.json")))
