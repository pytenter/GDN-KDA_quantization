"""Fit per-head masks without opening endpoint answers or holdout tensors."""
import argparse
import hashlib
import time
import torch
from capture import torch_file
from mechanism import (correction, GDNReadout, layer_anchor, screen, shortlist_scores,
                       weighted_errors,sr_candidate)
from mixed import ValueBasis,sylvester
from study import ANCHORS,HORIZON,RANDOM_SEEDS,ROOT,digest,panel,read,save_json


def load_refs(root,role):
    completed=read(root/"complete.json")
    refs=[]
    for d in panel():
        if d["role"]!=role:continue
        file=root/(d["id"]+".pt")
        assert digest(file)==completed["documents"][d["id"]]
        obj=torch.load(file,map_location="cpu",weights_only=True,mmap=True)
        assert obj["role"]==role and obj["document_sha256"]==d["sha"]
        refs.append(obj)
    return refs


def ordered(scores):
    return torch.argsort(scores,dim=-1,descending=True,stable=True)


def random_order(kind,layout,layer,heads,seed):
    raw=f"{kind}/{layout}/{layer}/{seed}".encode()
    gen=torch.Generator().manual_seed(int.from_bytes(hashlib.sha256(raw).digest()[:8],"little"))
    return torch.stack([torch.randperm(128,generator=gen) for _ in range(heads)])


def fit_gdn(docs,layer,basis,h,geometry):
    scores={}
    for layout in ("col","row_c"):
        total=None
        drivers=[]
        for doc in docs:
            for a in ANCHORS:
                d=correction(layer_anchor(doc,layer,a,16),"gdn",basis,h)
                drivers.append(d)
                result=screen(d,geometry,layout).double()
                total=result if total is None else total+result
        full=total/len(drivers)
        order=ordered(full)
        shortlist=order[:,:24]
        short=sum(shortlist_scores(d,geometry,layout,shortlist).double() for d in drivers)/len(drivers)
        rank=torch.cat((shortlist.gather(1,ordered(short)),order[:,24:]),1)
        scores[layout]=dict(order=rank.cpu(),single_pulse_all=full.cpu(),shortlist=shortlist.cpu(),
                            persistent_shortlist_gain=short.cpu())
    return scores


def fit_decay(docs,tune,layer,kind,h):
    def anchors(ds):
        return [layer_anchor(doc,layer,a,HORIZON,False) for doc in ds for a in ANCHORS]
    fit,sel=anchors(docs),anchors(tune)
    rms=(sum(d["s"].double().square().mean(-2) for d in fit)/len(fit)).sqrt().float()
    def scores(drives,basis,layout):
        vals=[weighted_errors(d["s"],d["a"],basis,layout) for d in drives]
        return [sum(v[k] for v in vals)/len(vals) for k in range(2)]
    powers=(0.,.25,.5,.75,1.)
    choices=[];objectives=[];trial=[]
    for power in powers:
        basis=sr_candidate(rms,power)
        e8,_=scores(fit,basis,"row_g")
        rank=ordered(e8)
        v8,v16=scores(sel,basis,"row_g")
        J=v8.sum(-1)+(v16-v8).gather(1,rank[:,:16]).sum(-1)
        choices.append(basis);objectives.append(J);trial.append(e8)
    Js=torch.stack(objectives)
    pick=Js.argmin(0)
    heads=torch.arange(rms.size(0),device=rms.device)
    scale=torch.stack([b.scale for b in choices])[pick,heads]
    perm=torch.stack([b.order for b in choices])[pick,heads]
    chosen=torch.stack(trial)[pick,heads]
    result={"SR_row_g":dict(order=ordered(chosen).cpu(),score=chosen.cpu(),scale=scale.cpu(),
              perm=perm.cpu(),power_ids=pick.cpu(),power_options=powers,eq16_tune=Js.cpu())}
    if kind=="kda":
        for name,layout in (("I","row_r"),("H","row_r"),("H","row_g")):
            basis=ValueBasis(name,h)
            e8,_=scores(fit,basis,layout)
            result[name+"_"+layout]=dict(order=ordered(e8).cpu(),score=e8.cpu())
    return result


@torch.inference_mode()
def main(kind):
    base=ROOT/"run"/kind
    folder=base/"fit";folder.mkdir(exist_ok=True,parents=True)
    refs=base/"reference"; manifest=read(refs/"complete.json")
    fit,tune=load_refs(refs,"fit"),load_refs(refs,"tune")
    h=sylvester(128,"cuda")
    files=["mixed.py","study.py","models.py","capture.py","mechanism.py","fit.py"]
    deps={f:digest(ROOT/f) for f in files}
    frozen=dict(model=kind,source=deps,geometry=digest(refs/"geometry.pt"),archives={d["id"]:manifest["documents"][d["id"]] for d in fit+tune},
        fit=[d["id"] for d in fit],tune=[d["id"] for d in tune],anchors=ANCHORS,
        gdn_screen=16,gdn_persistent_shortlist=24,gdn_refinement_steps=16,full_model_joint_replay_steps=64,
        damp_decay_horizon=256,random_mask_seeds=RANDOM_SEEDS,nominal_protection=16)
    key=hashlib.sha256(repr(frozen).encode()).hexdigest()
    geom=torch.load(refs/"geometry.pt",mmap=True,map_location="cpu",weights_only=True)
    layers=sorted(geom)
    for layer in layers:
        dst=folder/f"layer_{layer:02}.pt"
        meta=dst.with_suffix(".json")
        if meta.exists():
            r=read(meta)
            assert r["input_key"]==key and r["sha256"]==digest(dst)
            continue
        tick=time.monotonic()
        result=fit_decay(fit,tune,layer,kind,h)
        if kind=="gdn":
            projection=GDNReadout(geom[layer])
            for mode in ("I","H"):
                for layout,rec in fit_gdn(fit,layer,mode,h,projection).items():
                    result[mode+"_"+layout]=rec
        for method,item in result.items():
            heads,width=item["order"].shape
            layout=method.split("_",1)[1]
            item["random"]={s:random_order(kind,layout,layer,heads,s) for s in RANDOM_SEEDS}
            assert torch.equal(item["order"].sort(-1).values,torch.arange(width).expand(heads,width))
        torch_file(dst,result)
        save_json(meta,dict(input_key=key,sha256=digest(dst),elapsed=time.monotonic()-tick))
        print("fit",kind,layer,round(time.monotonic()-tick,2),flush=True)
    frozen["layers"]={str(i):digest(folder/f"layer_{i:02}.pt") for i in layers}
    frozen["basis"]="Fixed normalized Sylvester, K for GDN, V for KDA. SR grid powers are model-specific calibration choices."
    save_json(folder/"masks_frozen.json",frozen)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("model",choices=("gdn","kda"));main(p.parse_args().model)
