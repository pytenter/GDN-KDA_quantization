"""Same incoming FP state, attention/conv caches, fixed future tokens, real out_proj hooks."""
import argparse
import copy
import time
import torch
from capture import Model
from fit import load_refs
from models import Boundary
from plans import assets,boundary,methods,mapped_state
from qualify import Readouts,test_model
from study import ROOT,ANCHORS,FUTURE,digest,read,save_json


def fork_state(model,native,cache,target):
    # Each trial owns all mutable KV/conv tensors. The recurrent numerical bank
    # contains only the newly packed copy of the same incoming FP anchor.
    if model.kind=="gdn":
        branched=target.new_cache()
        for dest,src in zip(branched.layers,cache.layers):
            for k,v in vars(src).items():
                if k!="recurrent_states":setattr(dest,k,copy.deepcopy(v))
        for k,v in vars(cache).items():
            if k not in ("layers","update_recurrent_state"): setattr(branched,k,copy.deepcopy(v))
    else:
        branched=copy.deepcopy(cache)
        for i in model.layers:branched.layers[i].keys=target.marker
    for i in model.layers:
        target.write(i,mapped_state(model,target,i,native.values[i]).unsqueeze(0))
    return branched


@torch.inference_mode()
def main(kind,only=None):
    base=ROOT/"run"/kind; bank=assets(kind); model=Model(kind)
    fit_hash=digest(base/"fit/masks_frozen.json")
    docs=load_refs(base/"reference","holdout")
    if not (base/"qualification/real_model.json").exists():test_model(model,bank,docs[0])
    if only==["qualify"]:return
    plans=methods(kind)
    if only:plans={n:plans[n] for n in only}
    for doc in docs:
        ids=doc["ids"]
        native=Boundary(model,storage="fp32")
        cache=native.new_cache()
        cursor=0
        for anchor in ANCHORS:
            with native:
                if cursor==0:
                    logits,cache=model.forward(ids[:anchor],cache,0)
                else:
                    for pos in range(cursor,anchor):logits,cache=model.forward(ids[pos:pos+1],cache,pos)
                cursor=anchor
            reference_steps=None
            if kind=="gdn":
                for i,v in native.values.items():
                    assert torch.equal(v.cpu(),doc["layers"][i]["states"][anchor]),("nonrepeatable FP anchor",i,anchor)
            else:
                # Ling may select different BF16 reductions across cold processes. All trials
                # start from the same actual attention/conv and FP recurrence of this process.
                # A second, independent FP fork below must reproduce this reference exactly.
                anchor_differences={}
                for i,v in native.values.items():
                    other=doc["layers"][i]["states"][anchor].cuda()
                    anchor_differences[i]=float((v-other).norm()/other.norm().clamp_min(1e-12))
                r=Readouts()
                with Boundary(model,storage="fp32",recorder=r) as control:
                    baseline=fork_state(model,native,cache,control)
                    reference_steps=[]
                    repeat=[]
                    for pos in range(anchor,anchor+FUTURE):
                        _,baseline=model.forward(ids[pos:pos+1],baseline,pos)
                        current=torch.stack([r.output[i] for i in model.layers])
                        reference_steps.append(current.clone())
                        previous=torch.stack([doc["layers"][i]["out"][pos-ANCHORS[0]] for i in model.layers]).cuda()
                        repeat.append(((previous-current).square().sum(-1)/previous.square().sum(-1).clamp_min(1e-12)).tolist())
                    control.check(baseline,FUTURE+1)
                    del baseline
                save_json(base/"qualification"/doc["id"]/f"fp_repeats_{anchor}.json",
                    dict(anchor=anchor,layer_order=list(model.layers),archived_vs_fresh_anchor_relative_l2=anchor_differences,
                         archived_vs_fresh_per_step_per_layer_relative_mse=repeat,
                         first_different_layer=next((i for i,v in anchor_differences.items() if v),None)))
            for label,m in plans.items():
                path=base/"replay"/doc["id"]/str(anchor)/(label+".json")
                if path.exists():
                    old=read(path);assert old["mask_sha256"]==fit_hash and old["steps"]==FUTURE
                    continue
                tap=Readouts()
                t=time.monotonic()
                with boundary(model,m,bank,tap) as b:
                    branch=fork_state(model,native,cache,b)
                    per_step=[]
                    for pos in range(anchor,anchor+FUTURE):
                        _,branch=model.forward(ids[pos:pos+1],branch,pos)
                        ref_index=pos-ANCHORS[0]
                        fp=(reference_steps[pos-anchor] if reference_steps is not None else
                            torch.stack([doc["layers"][i]["out"][ref_index] for i in model.layers]).cuda())
                        actual=torch.stack([tap.output[i] for i in model.layers])
                        err=(actual-fp).square().sum(-1)/fp.square().sum(-1).clamp_min(1e-12)
                        per_step.append(err.cpu())
                    step=torch.stack(per_step)
                    assert torch.isfinite(step).all()
                    b.check(branch,FUTURE+1)
                    if label=="FP" and step.max().item()!=0:
                        j,i=(step>0).nonzero()[0].tolist()
                        raise RuntimeError(("FP clone differs",doc["id"],anchor+j+1,list(model.layers)[i],float(step[j,i])))
                    del branch
                save_json(path,dict(model=kind,method=label,document=doc["id"],source_sha256=doc["document_sha256"],
                    anchor_consumed=anchor,first_perturbed_read_token=anchor+1,steps=FUTURE,mask_sha256=fit_hash,
                    layers=list(model.layers),per_step_per_layer_relative_mse=step.tolist(),mean=step.double().mean().item(),
                    actual_seconds=time.monotonic()-t))
                print("joint replay",doc["id"],anchor,label,round(step.double().mean().item(),7),flush=True)
    if not only:save_json(base/"replay/complete.json",dict(documents=[d["id"] for d in docs],anchors=ANCHORS,
            steps=FUTURE,methods=list(plans),masks=fit_hash))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("model",choices=("gdn","kda"));p.add_argument("--only",nargs="+")
    a=p.parse_args();main(a.model,a.only)
