"""Compare the first real prefill before and after SM86 graph capture on fixed inputs."""
from pathlib import Path
import sys

from host55 import ROOT55

sys.path[:0]=[str(Path.cwd()),str(ROOT55/"graph")]
import torch
import graph_run
from kda_fused_audit import FixedBatch, tensor_sha, state_sha, trajectory
from kda_fast_state import FusedBank
from plans import methods
from study import panel,read,save_json


@torch.inference_mode()
def probe(wrapper,tok,model,fit,rt):
    slot=Path.cwd().name
    model.graph_wrapper=wrapper
    doc=next(d for d in panel() if d["role"]=="holdout")
    ids=tok(doc["text"],add_special_tokens=False).input_ids[:96]
    base=read(Path.cwd()/"run/kda_fused/qualification/token_replay.json")["rows"][doc["id"]+"/DAMP16"]["fused"][0]
    data={}
    def sample(name,cls):
        tensors={}
        class Trace(cls):
            def hook(self,phase,fn,disp,kw):
                trace=phase=="extend" and self.layer==0
                if trace:
                    for k,v in kw.items():
                        if isinstance(v,torch.Tensor) and v.is_floating_point() and v.numel():
                            tensors[k]=tensor_sha(v)
                y=super().hook(phase,fn,disp,kw)
                if trace:tensors["readout"]=tensor_sha(y[0] if isinstance(y,tuple) else y)
                return y
        with Trace(model,methods("kda")["DAMP16"],fit) as bank:
            req=FixedBatch(wrapper,tok,ids)
            sampled,logits=req.extend()
            st=state_sha(bank)
            data[name]=dict(logits=tensor_sha(logits),matches_reference=tensor_sha(logits)==base["logits"],
                            first_state_matches=base["saved_by_layer"]["0"]==st["0"],first_layer=tensors,
                            sampled=int(sampled.item()),tf32=torch.backends.cuda.matmul.allow_tf32,
                            cudnn_tf32=torch.backends.cudnn.allow_tf32,
                            float_matmul=torch.get_float32_matmul_precision())
        save_json(ROOT55/"ops"/(slot+"-graph-prefill-probe.json"),data)
        print(name, data[name]["matches_reference"], data[name]["first_state_matches"], flush=True)
    if slot=="gpu2":
        sample("cold_graph",graph_run.GraphBank)
        sample("after_capture_eager",FusedBank)
        sample("warm_graph",graph_run.GraphBank)
    else:
        sample("cold_eager",FusedBank)
        sample("warm_graph",graph_run.GraphBank)
        sample("after_capture_eager",FusedBank)


@torch.inference_mode()
def plain(wrapper,tok,model,fit,rt):
    slot=Path.cwd().name
    model.graph_wrapper=wrapper
    doc=next(d for d in panel() if d["role"]=="holdout")
    ids=tok(doc["text"],add_special_tokens=False).input_ids[:416]
    target=read(Path.cwd()/"run/kda_fused/qualification/token_replay.json")["rows"][doc["id"]+"/DAMP16"]["fused"]
    method=methods("kda")["DAMP16"]
    class Fenced(graph_run.GraphBank):
        def hook(self,phase,fn,disp,kw):
            if phase=="extend" and self.layer==0:torch.cuda.synchronize()
            return super().hook(phase,fn,disp,kw)
    seq=([("cold",graph_run.GraphBank),("plain_eager",FusedBank),("repeat",graph_run.GraphBank),("fence",Fenced)]
         if slot=="gpu2" else [("eager_first",FusedBank),("after_warmup",graph_run.GraphBank),("fence",Fenced),("repeat",graph_run.GraphBank)])
    result={}
    for name,kind in seq:
        fresh=trajectory(wrapper,tok,model,fit,method,kind,ids,64)
        result[name]=dict(first=fresh[0]["logits"],exact=fresh==target,positions=sum(a==b for a,b in zip(fresh,target)),
                          first_diff=None if fresh==target else graph_run.first_difference(target,fresh),
                          float_matmul=torch.get_float32_matmul_precision())
        print(name,result[name],flush=True)
        save_json(ROOT55/"ops"/(slot+"-plain-graph-probe.json"),result)


if __name__=="__main__":
    metadata=graph_run.backend()
    with graph_run.delayed_graph_startup():
        graph_run.ling("qualify",[],bank_type=graph_run.GraphBank,prepare=plain if sys.argv[1:]==["plain"] else probe,metadata=metadata)
