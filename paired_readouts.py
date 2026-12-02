"""Match task rescues to a question-level fixed continuation, after mask freeze.
Feed the FP endpoint's own tokens to each arm; never fit or change a ranking here.
"""
import argparse
import torch
from models import Model
from plans import assets,boundary,methods
from qualify import Readouts
from study import ROOT,read,save_json,digest,FUTURE
from endpoint_protocol import ints_sha

@torch.inference_mode()
def main(kind,questions=None,seeds=None):
    base=ROOT/"run"/kind;protocol=read(base/"endpoint_protocol.json")
    wanted=[]
    for f in sorted((base/"endpoints/formal").glob("*/*/FP/validated.json")):
        q,seed=f.parent.parent.parent.name,int(f.parent.parent.name)
        if questions and int(q[-2:]) not in questions or seeds and seed not in seeds:continue
        raw=f.parent/"result.json"
        assert digest(raw)==read(f)["sha256"]
        record=read(raw);ref_ids=record["output_ids"][:FUTURE]
        labels=[d.parent.name for d in sorted(f.parent.parent.glob("*/validated.json"))]
        if "H8" not in labels:continue
        out=base/"question_replay"/q/str(seed)
        if not any(not (out/(label+".json")).exists() for label in labels):continue
        wanted.append((q,seed,out,ref_ids,labels,digest(raw)))
    if not wanted:return
    model=Model(kind);bank=assets(kind);plans=methods(kind)
    def trial(m,prompt,ids):
        tap=Readouts()
        output=[]
        with boundary(model,m,bank,tap) as b:
            cache=b.new_cache();_,cache=model.forward(prompt,cache,0)
            for j,token in enumerate(ids):
                _,cache=model.forward([token],cache,len(prompt)+j)
                output.append(torch.stack([tap.output[i] for i in model.layers]))
            b.check(cache,1+len(ids))
        return torch.stack(output)
    for q,seed,out,ids,labels,raw_sha in wanted:
        prompt=protocol["cases"][q]["ids"]
        fp=trial(plans["FP"],prompt,ids)
        for label in labels:
            dest=out/(label+".json")
            if dest.exists():
                assert read(dest)["fp_endpoint_sha256"]==raw_sha
                continue
            actual=trial(plans[label],prompt,ids)
            e=(actual-fp).square().sum(-1)/fp.square().sum(-1).clamp_min(1e-12)
            assert torch.isfinite(e).all()
            save_json(dest,dict(question=q,seed=seed,arm=label,steps=len(ids),fp_endpoint_sha256=raw_sha,
                      frozen_mask_sha256=protocol["frozen_masks"],driver_ids_sha256=ints_sha(ids),
                      layers=list(model.layers),per_step_relative_mse=e.tolist(),mean=float(e.double().mean()),
                      backend="Actual HF model; same as Qwen generation. Ling generation uses SGLang with the frozen sampler."))
        print("matched question-level readout",q,seed,len(ids),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("kind",choices=("gdn","kda"));p.add_argument("--questions",nargs="+",type=int)
    p.add_argument("--seeds",nargs="+",type=int);a=p.parse_args();main(a.kind,a.questions,a.seeds)
